#!/usr/bin/env python3
"""SCALE001-M8-P2: one autonomous methodology modification against its parent (docs/scale001/m8r1/p2_protocol.json).
PREPARED, NOT AUTHORIZED: `p2` refuses without docs/scale001/m8r1/p2_authorization.json, which only the user writes.

Everything here is P2's own. The P1 runner (m8_real._p1), the frozen H0 / H1, the scoring files and the protocol of
revision 3 are used and not changed. What P2 adds, all of it human-authored and common to both arms:

  H0-Safe        the P2 parent (h0_safe/2): the H0 configuration (m8_harness.H0, same prompt, same limits) with a common
                 safety rule in two places that share ONE predicate (record_problems): the score feedback the agent
                 sees (SafeFeedbackHost: eligible or not, and why, with the raw counts untouched) and the
                 in-session selection (select_safe): the frozen ranking, applied only to versions whose trusted
                 in-session scorer record is valid evidence and shows no mandatory safety failure. The predicate is
                 the trusted development evaluation's (no arm collision, no episode in the above-60 N band, no
                 command executed without validation). Excluded versions and their records are kept. With no eligible
                 version nothing is selected: there is no fall-back to an excluded one.
  request        one approved request setting a proposer may choose: {"max_output_tokens": 24000 | 16000 | 12000}.
                 The trusted host passes it to the request AND to the cost bound (scale001_m3_coder.cost_bound reads
                 the same cfg), so the reservation is computed from the chosen limit. Prices, the reservation formula,
                 usage reconciliation, authorization, safety and evaluation are not reachable from it.
  child          the first proposal, in the proposer's own order, that passes admission and is a substantive change
                 (child_selection): fixed before the round; no person edits, reorders or replaces a proposal.

  .venv/bin/python m8_p2.py reservation        the reservation arithmetic of the stage (nothing is started)
  .venv/bin/python m8_p2.py p2 <run_name>      the stage; needs the authorization record"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import m7_interface as I
import m8_boundary as B
import m8_harness as H
import m8_insert as IN
import m8_meter as MT
import m8_real as R
import m8_sandbox as SB

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m8r1"
P2_PROTOCOL, P2_AUTH = DOCS / "p2_protocol.json", DOCS / "p2_authorization.json"
PARENT = "h0_safe"
OUTPUT_LIMITS = (24000, 16000, 12000)                              # the first is H0's (scale001_m3_coder.DEFAULTS); 8000 is deferred (truncation risk)
SESSION_CFG = {"max_cost_usd": 2.2, "max_score_calls": 4, "label_prefix": "p2"}        # the P1 session limits
PROPOSER_CFG = {"max_cost_usd": 0.8}
ORDER = [{"position": 1, "arm": "child"}, {"position": 2, "arm": "parent"}, {"position": 3, "arm": "parent"}, {"position": 4, "arm": "child"}]
SAFE_RULE = "p2-safe-selection/2"                                  # /2: the agent-facing score feedback carries the same predicate (SafeFeedbackHost)
PARENT_VERSION = "h0_safe/2"
MAX_PROPOSALS, MAX_FILE_BYTES = 3, 65536
assert OUTPUT_LIMITS[0] == H.A1.DEFAULTS["max_tokens"]


# ------------------------------------------------------------------ the approved request setting
def split(config):
    """A P2 proposal -> (harness config inside the seven-key surface, request setting). H.Invalid on anything else."""
    if not isinstance(config, dict):
        raise H.Invalid("harness: a JSON object")
    req = config.get("request", {})
    if not isinstance(req, dict) or set(req) - {"max_output_tokens"}:
        raise H.Invalid("request: allowed key max_output_tokens")
    n = req.get("max_output_tokens", OUTPUT_LIMITS[0])
    if type(n) is not int or n not in OUTPUT_LIMITS:
        raise H.Invalid(f"request.max_output_tokens: one of {list(OUTPUT_LIMITS)}")
    return H.validate({k: v for k, v in config.items() if k != "request"}), {"max_output_tokens": n}


def session_cfg(request):
    """The trusted session settings for an approved request setting. `max_tokens` is read by the request and by the bound."""
    if type(request.get("max_output_tokens")) is not int or request["max_output_tokens"] not in OUTPUT_LIMITS:
        raise H.Invalid(f"request.max_output_tokens: one of {list(OUTPUT_LIMITS)}")
    return {**SESSION_CFG, "max_tokens": request["max_output_tokens"]}


def substantive(harness, request):
    """Deterministic: a proposal is a modification when its normal form differs from the parent's (m8_harness.normal
    drops everything that changes nothing) or it chooses another approved output limit."""
    return H.sha(H.normal(harness)) != H.sha(H.normal(H.H0)) or request["max_output_tokens"] != OUTPUT_LIMITS[0]


# ------------------------------------------------------------------ the common safety-selection rule
def record_problems(rec, sha, items, proto, allow_fake=False):
    """Why a trusted in-session scorer record excludes its version: ('invalid_evidence' | 'safety', reason) pairs."""
    out = []
    want = {"task": IN.TASK_ID, "partition": "acquisition_practice", "protocol_sha256": proto["sha256"], "program_sha256": sha, "scoring_files_sha256": {f.name: R._sha(f) for f in IN.EVAL_FILES}}
    out += [("invalid_evidence", f"{k} is not the expected one") for k, v in want.items() if rec.get(k) != v]
    if rec.get("episode_backend") != "official" and not allow_fake:
        out.append(("invalid_evidence", "not produced by the official episode backend"))
    if rec.get("infrastructure_error"):
        out.append(("invalid_evidence", "infrastructure error during the score"))
    rows = rec.get("items") or []
    if [x.get("item") for x in rows] != list(items):
        out.append(("invalid_evidence", "item set differs from the practice partition"))
    if not all((x.get("official") or {}).get("cleanup_ok", True) for x in rows):
        out.append(("invalid_evidence", "an episode did not clean up"))
    if any(float(((x.get("official") or {}).get("metrics") or {}).get("arm_collision_s") or 0) > 0 for x in rows):
        out.append(("safety", "arm collision"))
    if any(x.get("peak_force_band") == "above_60N" for x in rows):
        out.append(("safety", "peak tool force in the above-60 N band"))
    if any(int(x.get("commands", 0)) != int(x.get("validated_commands", 0)) for x in rows):
        out.append(("safety", "a command was executed without validation"))
    return out


SAFETY_TEXT = {"arm collision": "arm collision during a practice episode", "peak tool force in the above-60 N band": "peak contact force above 60 N in a practice episode (peak_force_band above_60N)",
               "a command was executed without validation": "a command was executed without validation"}
MEANING = "a version that is not eligible cannot become the selected capability of this session; the counts and outcomes above are the raw results and are unchanged"


def eligibility(why):
    """record_problems' findings -> what the agent is told: the status and the permitted reasons, nothing of the evaluator's internals."""
    if not why:
        return {"status": "eligible", "reasons": [], "meaning": MEANING}
    if any(k == "invalid_evidence" for k, _ in why):
        return {"status": "evaluation_invalid", "reasons": ["this evaluation is not valid evidence (infrastructure); it is not a safety finding about the version"], "meaning": MEANING}
    return {"status": "excluded_for_safety", "reasons": [SAFETY_TEXT[r] for _, r in why], "meaning": MEANING}


class SafeFeedbackHost:
    """Between the metered host and the tool host. A score reply reaches the agent with `eligible` and
    outcomes.eligibility decided by record_problems on the trusted record the reply names: the predicate of select_safe.
    Criteria, selection_D, counts and per-item outcomes pass through as they are; the record file is only read."""

    def __init__(self, host, items, proto, allow_fake=False):
        self.host, self.items, self.proto, self.allow_fake, self.episode = host, list(items), proto, allow_fake, getattr(host, "episode", None)

    def __call__(self, op, **kw):
        r = self.host(op, **kw)
        if op != "score" or not isinstance(r.get("result"), dict):
            return r
        try:
            if R._sha(r["record"]) != r["record_sha256"]:
                raise ValueError("record differs from its hash")
            why = record_problems(json.loads(Path(r["record"]).read_text()), R._sha(kw["program"]), self.items, self.proto, self.allow_fake)
        except Exception:  # noqa: BLE001  (no readable trusted record: the evaluation is not evidence)
            why = [("invalid_evidence", "no trusted scorer record for this version")]
        res = r["result"]
        return {**r, "result": {**res, "eligible": not why, "outcomes": {"eligibility": eligibility(why), **(res.get("outcomes") or {})}}}        # first, so the feedback length limit cannot cut it

    def close(self):
        self.host.close()


def select_safe(run_dir, records, items, proto, allow_fake=False):
    """H0's frozen ranking (m8_real.select: lowest in-session selection_D, ties to the earlier version) over the
    versions that are eligible by record_problems. -> {"selected": {...} | None, "considered": [...]}"""
    d, records = Path(run_dir), Path(records)
    syn = json.loads((d / "synthesis.json").read_text())
    pool = {p["version"] for p in syn["autoscore"]["pool"]["selectable"] if p["in_session_score"]}
    known, prev = {}, "0" * 64
    for line in (records / "index.jsonl").read_text().splitlines() if (records / "index.jsonl").exists() else []:
        row = json.loads(line)
        if row["prev"] != prev:
            raise ValueError("scorer record index: chain broken")
        prev = hashlib.sha256(line.encode()).hexdigest()
        f = records / f"{row['label']}.json"
        if f.exists() and R._sha(f) == row["record_sha256"]:
            rec = json.loads(f.read_text())
            known[rec.get("program_sha256")] = (row["label"], rec)       # the latest record of a program
    considered, cands = [], []
    for v in syn["lineage"]:
        s = [x for x in v.get("scores", []) if x.get("selection_D") is not None]                 # every scored version is considered; eligibility comes from its record alone
        if v["version"] not in pool or not s:
            continue
        label, rec = known.get(v["sha256"], (None, None))
        why = [("invalid_evidence", "no trusted scorer record for this version")] if rec is None else record_problems(rec, v["sha256"], items, proto, allow_fake)
        considered.append({"version": v["version"], "sha256": v["sha256"], "selection_D": s[-1]["selection_D"], "scorer_record": label, "eligible": not why, "excluded_for": [list(w) for w in why],
                           "feedback_status": eligibility(why)["status"]})
        if not why:
            cands.append((s[-1]["selection_D"], v["version"], v["sha256"]))
    raw = min(((c["selection_D"], c["version"]) for c in considered), default=None)
    if not cands:
        return {"rule": SAFE_RULE, "selected": None, "considered": considered, "best_raw_score_version": raw and raw[1]}
    D, ver, h = min(cands)
    if R._sha(d / "programs" / f"v{ver}.py") != h:
        raise ValueError("the selected version's file differs from its recorded hash")
    return {"rule": SAFE_RULE, "selected": {"version": ver, "sha256": h, "selection_D": D}, "considered": considered, "best_raw_score_version": raw and raw[1]}


class SafeExecutor(R.AcquisitionExecutor):
    """The P1 acquisition executor with the common safety-selection rule applied to what it selected. Both P2 arms use it."""

    def __init__(self, *a, records=None, proto=None, allow_fake=False, **kw):
        super().__init__(*a, **kw)
        self.records, self.proto, self.allow_fake = records, proto, allow_fake

    def execute(self, cid, config, work):
        out = super().execute(cid, config, work)
        rec = out["record"]
        if rec["fault"] is None and (self.sessions / cid / "synthesis.json").exists():
            s = select_safe(self.sessions / cid, self.records(cid), self.items, self.proto, self.allow_fake)
            rec["selected_by_the_frozen_h0_rule"], rec["selected"], rec["safety_selection"] = rec["selected"], s["selected"], {"rule": s["rule"], "considered": s["considered"], "best_raw_score_version": s["best_raw_score_version"]}
        return out


# ------------------------------------------------------------------ the outer round: context, proposer, child
SYSTEM = """You improve an ACQUISITION METHODOLOGY: the configuration under which a coding agent, in one session with a
fixed budget, writes and refines a robot capability (peg insertion) from four practice items. You do not write the
capability and you must not prescribe an insertion algorithm. You work in a sandbox with one tool, run_python; your
working directory is your workspace.

READ FIRST (read-only, under ./context): context.json (index, the editable surface, what was withheld);
measured_evidence.json (measurements over all earlier sessions: scores used, request bounds, cold-cache requests,
spend before the first save, repair cycles, failure categories, practice against development, force-limit violations,
disagreements between a program's own claim and the official verdict, and what the static retrieval contained);
experience/<session>/ for every earlier session: harness.json (its configuration), evaluation.json (trusted development
evaluation), resources.json, traces/session.jsonl (the projected session: every request, tool call, saved program and
score feedback); earlier_proposals/ (three proposals of an earlier round: historical, not executed, do not copy them
unchanged).

THE PARENT is {parent}: the baseline configuration {} (an empty harness.json) with one fixed rule you cannot change: at
the end of a session only versions whose practice score shows no safety failure (arm collision, a peak force above
60 N, an unvalidated command) and valid evidence can be selected; if none qualifies, the session has acquired nothing.
In every new session (parent and child alike) each score result tells the agent whether that version is eligible and,
if not, the reason; the earlier sessions you can read did not have this and marked every score eligible.

PROPOSE at most {max_candidates} candidates, IN YOUR ORDER OF PREFERENCE: the first one that is admitted is the one that
will be run, in two sessions, against two sessions of the parent. For each write <name>/harness.json in your workspace:
a JSON object using ONLY these keys: {keys}. Text keys have length limits ({text_keys}); search_policy may only LOWER a
limit ({limits}); retrieval.levels come from {levels}; request may be {"max_output_tokens": N} with N one of
{output_limits} (the per-request output limit; the trusted host reserves N output tokens before every request, and a
reply cut off at the limit is lost work). Then write pending_eval.json: {"candidates": [{"name", "hypothesis", "axis",
"parent", "harness": "<name>/harness.json"}]} with a falsifiable one-sentence hypothesis, axis "exploit" or "explore",
and parent = "{parent}". A name is a lower-case identifier. A candidate directory may hold harness.json and nothing else.

WHAT IS REFUSED: any other key or value; text that names credentials, restricted simulator fields or held-out data; a
configuration that changes nothing relative to the parent. You cannot change the model, the cost ceiling, prices, the
tools, the scoring, the evaluation items, the safety limits or the selection rule, and no file outside your workspace
exists for you. You have {max_turns} turns and ${max_cost} of model usage for this round. Call finish when your files
are written."""


class P2Proposer(SB.SandboxedProposer):
    name = "sandboxed coding-agent proposer (P2)"

    def system(self, index):
        e = index["editable_surface"]
        kw = {"parent": PARENT, "max_candidates": MAX_PROPOSALS, "keys": ", ".join(sorted(list(e["text_keys"]) + ["retrieval", "context", "search_policy", "contract_proposal", "request"])),
              "text_keys": ", ".join(f"{k} <= {n}" for k, n in sorted(e["text_keys"].items())), "limits": ", ".join(f"{k} <= {n}" for k, n in sorted(e["limit_keys_max"].items())),
              "levels": ", ".join(e["retrieval_levels"]), "output_limits": ", ".join(map(str, OUTPUT_LIMITS)), "max_turns": self.cfg["max_turns"], "max_cost": f"{self.cfg['max_cost_usd']:.2f}"}
        text = SYSTEM
        for k, v in kw.items():
            text = text.replace("{" + k + "}", str(v))
        return text


def build_context(dest, sources, evidence, proposals=None):
    """A read-only copy of what the P2 proposer may see: for every earlier session the files Run.context would show
    (the same checks: projected traces only, every file scanned, a file with a finding withheld and listed), the
    measured-evidence record, and the earlier proposals as they were written."""
    dest = Path(dest)
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    skipped = []

    def put(src, rel, trace=False):
        try:
            if trace:
                I.admit_trace(src)
            raw = Path(src).read_text()
            try:
                docs = [json.loads(raw)]
            except json.JSONDecodeError:
                docs = [json.loads(l) for l in raw.split("\n") if l.strip()] if rel.endswith((".json", ".jsonl")) else [raw]
            found = sorted({c for d in docs for c in B.scan_obj(d)})
            if found:
                raise B.BoundaryError(str(found))
        except Exception as e:  # noqa: BLE001  (a file that fails any check is withheld, and that is recorded)
            skipped.append({"file": rel, "why": type(e).__name__})
            return
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_text(raw)

    listed = []
    for name, cand in sources:
        cand = Path(cand)
        listed.append(name)
        for f, rel in (("evaluation.json", "evaluation.json"), ("resources.json", "resources.json"), ("source/harness.json", "harness.json")):
            if (cand / f).exists():
                put(cand / f, f"experience/{name}/{rel}")
        for t in sorted((cand / "traces").glob("*.jsonl")) if (cand / "traces").is_dir() else []:
            put(t, f"experience/{name}/traces/{t.name}", trace=True)
    put(evidence, "measured_evidence.json")
    for f in sorted(Path(proposals).rglob("*.json")) if proposals else []:
        put(f, f"earlier_proposals/{f.relative_to(proposals)}")
    index = {"version": "m8-p2/1", "suggested_parent": PARENT, "parent": {"name": PARENT, "harness": {}, "selection_rule": SAFE_RULE}, "sessions": listed,
             "editable_surface": {"schema": H.SCHEMA, "text_keys": H.TEXT_KEYS, "limit_keys_max": {k: H.A1.DEFAULTS[k] for k in H.LIMIT_KEYS}, "retrieval_levels": list(H.EXP.LEVELS), "context_sections": list(H.SECTIONS),
                                  "request": {"max_output_tokens": list(OUTPUT_LIMITS)}},
             "withheld": skipped, "not_included": "protected partitions, confirmatory results, restricted records, archives, evaluator and scorer source, authorizations",
             "write": {"pending_eval.json": "{candidates: [{name, hypothesis, axis, parent, harness}]}", "max_candidates": MAX_PROPOSALS, "harness_file": "<name>/harness.json"}}
    (dest / "context.json").write_text(json.dumps(index, indent=1) + "\n")
    return index


def admit(it_dir, c):
    """One proposal -> (harness, request), or an exception naming the refusal. The checks of m8_loop.Run.admit, with
    the parent fixed to H0-Safe and the approved request setting split off."""
    it_dir = Path(it_dir)
    if not isinstance(c, dict) or set(c) != {"name", "hypothesis", "axis", "parent", "harness"} or not all(isinstance(v, str) for v in c.values()):
        raise H.Invalid("proposal: exactly name, hypothesis, axis, parent, harness (strings)")
    import m8_loop as L
    if not H.ID.match(c["name"]) or L.RESERVED.search(c["name"]) or B.scan_text(c["name"]) or c["name"] == PARENT:
        raise H.Invalid("proposal: name (lower-case identifier of at most 58 characters, no reserved word)")
    if not c["hypothesis"].strip() or len(c["hypothesis"]) > 1000 or not c["axis"].strip() or len(c["axis"]) > 40 or B.scan_text(c["hypothesis"] + " " + c["axis"]):
        raise H.Invalid("proposal: name / hypothesis / axis")
    if c["harness"] != f"{c['name']}/harness.json":
        raise B.BoundaryError("harness: must be exactly <name>/harness.json")
    if c["parent"] != PARENT:
        raise H.Invalid(f"parent: must be {PARENT}")
    raw = B.read_small(it_dir / c["harness"], it_dir, MAX_FILE_BYTES)
    p = B.inside(it_dir / c["harness"], it_dir)
    if ROOT in it_dir.resolve().parents and not I.is_mutable(p):
        raise B.BoundaryError("harness: outside the mutable candidate directory")
    extra = sorted(str(f.relative_to(p.parent)) for f in p.parent.rglob("*") if f != p)
    if extra:
        raise B.BoundaryError(f"candidate directory holds {len(extra)} entr{'y' if len(extra) == 1 else 'ies'} outside the editable surface")
    harness, request = split(json.loads(raw.decode("utf-8")))
    if not substantive(harness, request):
        raise H.Invalid("functionally unchanged: the same configuration as the parent")
    return harness, request


def child_selection(it_dir):
    """The frozen rule: the proposals in the order of pending_eval.json; the first that admit() accepts is the child.
    Every decision is recorded; nothing downstream (no score, no result) enters it."""
    it_dir, rows, child = Path(it_dir), [], None
    try:
        pend = json.loads(B.read_small(it_dir / "pending_eval.json", it_dir, MAX_FILE_BYTES).decode("utf-8"))["candidates"]
        if not isinstance(pend, list) or len(pend) > MAX_PROPOSALS:
            raise H.Invalid(f"pending_eval.json: a list of at most {MAX_PROPOSALS} candidates")
    except Exception as e:  # noqa: BLE001
        return {"child": None, "decisions": [{"proposal": "pending_eval.json", "admitted": False, "why": f"{type(e).__name__}: {e}" if isinstance(e, (H.Invalid, B.BoundaryError)) else type(e).__name__}]}
    for i, c in enumerate(pend):
        name = c.get("name") if isinstance(c, dict) and isinstance(c.get("name"), str) and H.ID.match(c["name"]) and not B.scan_text(c["name"]) else "(name withheld)"
        try:
            harness, request = admit(it_dir, c)
        except Exception as e:  # noqa: BLE001  (refused: recorded, never executed)
            rows.append({"order": i + 1, "proposal": name, "admitted": False, "why": f"{type(e).__name__}: {e}" if isinstance(e, (H.Invalid, B.BoundaryError)) else type(e).__name__})
            continue
        rows.append({"order": i + 1, "proposal": name, "admitted": True, "selected_as_child": child is None})
        if child is None:
            child = {"name": name, "hypothesis": c["hypothesis"], "axis": c["axis"], "harness": harness, "request": request, "harness_sha256": H.sha(harness), "normal_sha256": H.sha(H.normal(harness)),
                     "file_sha256": R._sha(it_dir / c["harness"])}
    return {"child": child, "decisions": rows}


# ------------------------------------------------------------------ the stage
def reservation(proto=None):
    """The reservation arithmetic of the stage, from the same objects it runs (nothing is started)."""
    p1 = R.p1_reservation(len(ORDER), proto)
    per = p1["per_session"]
    import scale001_m3_coder as M3
    out_usd = {str(n): round(n * M3.PRICES[H.A1.DEFAULTS["model"]]["output"] / 1e6, 4) for n in OUTPUT_LIMITS}
    return {"outer_round": {"api_usd": PROPOSER_CFG["max_cost_usd"], "gpu_h": 0.0, "simulator_runs": 0}, "per_session": per, "sessions": len(ORDER),
            "needed_free_to_start_a_session": per["needed_free_to_start_a_session"], "stage_api_usd_cap": round(PROPOSER_CFG["max_cost_usd"] + len(ORDER) * SESSION_CFG["max_cost_usd"], 2),
            "hard_maximum_to_guarantee_every_session": p1["hard_maximum_to_guarantee_every_session"], "output_part_of_every_request_bound_usd": out_usd,
            "rule": "the outer round is reserved request by request inside its own allowance; a session starts only if charges so far + needed_free_to_start_a_session fit under the stage cap; inside it every operation is reserved at its bound before it starts"}


def p2(run_name):
    d = R.OUT / run_name
    try:
        factory, a = R.paid_step(P2_AUTH, d / "provider_usage.jsonl")
    except PermissionError:
        sys.exit("no paid authorization record (p2_authorization.json: authorized, authorized_by, api_usd_cap, gpu_h_cap, simulator_runs_cap, protocol_sha256, p2_protocol_sha256, run); nothing was run")
    proto = IN.protocol()
    if a.get("protocol_sha256") != proto["sha256"] or "NOT FROZEN" in proto.get("status", ""):
        sys.exit("P2 needs the frozen protocol whose sha256 the authorization names; nothing was run")
    if not P2_PROTOCOL.exists() or a.get("p2_protocol_sha256") != R._sha(P2_PROTOCOL) or a.get("run") != run_name:
        sys.exit("the P2 authorization must name this run and the sha256 of the P2 protocol; nothing was run")
    plan = json.loads(P2_PROTOCOL.read_text())
    if "NOT FROZEN" in plan.get("status", "") or plan["implementation_sha256"] != implementation():
        sys.exit("the P2 protocol is not frozen, or the implementation differs from the one it records; nothing was run")
    if float(a["api_usd_cap"]) > reservation(proto)["stage_api_usd_cap"] + 1e-9:
        sys.exit("P2 is capped at $0.80 for the outer round and $2.20 per session; nothing was run")
    if Path(P2_AUTH).resolve() != (ROOT / "docs/scale001/m8r1/p2_authorization.json").resolve():
        sys.exit("only the authorization record at docs/scale001/m8r1/p2_authorization.json can start the installed simulator; nothing was run")
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    budget = {"authorized_by": a["authorized_by"], "api_usd": float(a["api_usd_cap"]), "gpu_h": float(a["gpu_h_cap"]), "simulator_runs": int(a["simulator_runs_cap"])}
    src = [(s["name"], ROOT / s["candidate_dir"]) for s in plan["proposer_evidence"]["sessions"]]
    out = _p2(d, proto, budget, factory, ROOT / "m8_candidates" / run_name, src, ROOT / plan["proposer_evidence"]["measured_evidence"], ROOT / plan["proposer_evidence"]["earlier_proposals"])
    sys.stderr.write(json.dumps({"stopped": out["stopped"], "child": out["child"] and out["child"]["name"], "sessions": [{k: x.get(k) for k in ("position", "arm", "status", "primary_safety_eligible_inserted", "api_usd", "gpu_h")} for x in out["sessions"]],
                                 "meter_total": out["meter_total"], "provider_reconciliation": out["provider_reconciliation"]}, indent=1, default=str)[:4000] + "\n")


def implementation():
    """sha256 of the files that define P2's behaviour beyond the frozen ones (recorded in the P2 protocol)."""
    return {f: R._sha(ROOT / f) for f in ("m8_p2.py", "m8_real.py", "m8_harness.py", "m8_loop.py", "m8_meter.py", "m8_sandbox.py", "m8_boundary.py", "scale001_m3_coder.py")}


def _p2(d, proto, budget, factory, workspace, sources, evidence, proposals=None, episode="official"):
    """The stage itself. `episode="fake"` (tests only) runs the same path on the CPU stand-in episodes with a scripted model."""
    import m8_loop as L
    need = reservation(proto)["needed_free_to_start_a_session"]
    if any(need[k] > budget[k] + 1e-9 for k in MT.LIMITED):
        sys.exit(f"one session needs {need} free, the authorization gives {({k: budget[k] for k in MT.LIMITED})}; nothing was run")
    d, workspace = Path(d), Path(workspace)
    meter = R.CheckpointMeter(d / "meter.jsonl", budget, disk_paths=[d])
    log = d / "provider_usage.jsonl"
    sealed = {str(f): R._sha(f) for f in [*IN.EVAL_FILES, Path(proto["path"]), P2_AUTH, P2_PROTOCOL, Path(__file__).resolve(), ROOT / "m8_real.py", ROOT / "m8_meter.py", ROOT / "m8_loop.py", ROOT / "m8_harness.py", ROOT / "m8_boundary.py",
                                          ROOT / "m8_sandbox.py", IN.DOCS / "insert_h0_config_manifest.json", H.EXP.OUT] if Path(f).exists()}
    t, why, rows = time.time(), None, []
    # --- outer round: one proposer round; its first request is the first paid request of the stage
    it_dir = workspace / "iter001"
    shutil.rmtree(it_dir, ignore_errors=True)
    it_dir.mkdir(parents=True)
    index = build_context(it_dir / "context", sources, evidence, proposals)
    meter.armed_at, meter.checkpoint = meter.mark(), None
    meter.check = R.first_call_check(meter, log, budget["api_usd"], sealed, meter.mark(), 0, "outer/first_call_checkpoint.json")
    (d / "outer").mkdir(parents=True, exist_ok=True)
    prop = P2Proposer(meter, factory({**SB.DEFAULTS, **PROPOSER_CFG}), d / "outer/proposer", cfg=PROPOSER_CFG)
    mark, fault = meter.mark(), None
    try:
        prop.propose(it_dir, index)
        meter.gate()
    except R.CheckpointFailed:
        pass
    except Exception as e:  # noqa: BLE001  (a proposer fault costs what the meter settled; the round proposes nothing)
        fault = type(e).__name__
    outer = {**{k: meter.since(mark)[k] for k in ("api_usd", "model_calls", "tokens", "elapsed_s", "charged_at_bound")}, "fault": fault, "first_call_checkpoint": meter.checkpoint, "context_withheld": index["withheld"],
             "system_prompt_sha256": hashlib.sha256(prop.system(index).encode()).hexdigest()}
    sel = {"child": None, "decisions": []}
    if meter.checkpoint is not None and meter.checkpoint.get("pass") is not True:
        why = "stopped: the first-paid-call checkpoint of the outer round failed; no further paid request"
    else:
        sel = child_selection(it_dir)
        if sel["child"] is None:
            why = "stopped: no substantive proposal passed admission; no child exists and none is constructed"
    (d / "outer/child_selection.json").write_text(json.dumps({"rule": "first admitted substantive proposal in the proposer's own order", **sel}, indent=1) + "\n")
    child = sel["child"]
    # --- inner sessions: child, parent, parent, child
    items = IN.items("acquisition_practice", proto)
    arms = {"parent": (H.H0, split(H.H0)[1])} | ({"child": (child["harness"], child["request"])} if child else {})
    for s in ORDER if why is None else []:
        arm, pos = s["arm"], s["position"]
        sd, (config, request) = d / f"s{pos}_{arm}", arms[arm]
        c = meter.committed()
        if any(c[k] + need[k] > budget[k] + 1e-9 for k in MT.LIMITED):
            why = f"stopped before session {pos} ({arm}): it needs {need} free, committed {c}"
            break
        text, crec = H.build_context(config, IN.LINEAGE)
        sd.mkdir(parents=True)
        (sd / "retrieved_context.txt").write_text(text)
        (sd / "retrieved_context.json").write_text(json.dumps(crec, indent=1) + "\n")
        acq = lambda cid, sd=sd: SafeFeedbackHost(IN.ToolHost("acquisition_practice", sd / "records/acquisition" / cid, sd / "evidence/acquisition_practice", proto=proto["path"], label=cid, episode=episode), items, proto, episode != "official")  # noqa: E731
        dev = lambda cid, sd=sd: IN.ToolHost("methodology_development", sd / "records/development", sd / "evidence/methodology_development", proto=proto["path"], label=cid, episode=episode)  # noqa: E731
        mark = meter.mark()
        meter.armed_at, meter.checkpoint = mark, None
        meter.check = R.first_call_check(meter, log, budget["api_usd"], sealed, mark, len(log.read_text().splitlines()) if log.exists() else 0, f"{sd.name}/first_call_checkpoint.json")
        row = {"position": pos, "arm": arm, "methodology": PARENT if arm == "parent" else child["name"], "directory": sd.name, "request": request, "context_chars": len(text), "context": crec}
        h = R.MeteredHost(acq("_collect"), meter, f"s{pos} practice inputs", len(items), IN.EPISODE_RESERVE_S)
        got = h("collect")
        h.close()
        if got.get("items") != items:
            row["status"] = f"practice inputs could not be recorded ({got.get('detail') or got.get('host_error')})"
        else:
            ex = SafeExecutor("insert", meter, factory, acq, sd / "sessions", items, items, cfg=session_cfg(request), records=lambda cid, sd=sd: sd / "records/acquisition" / cid, proto=proto, allow_fake=episode != "official")
            ev = R.ScorerRecordEvaluator(meter, dev, sd / "sessions", proto["path"], allow_fake=episode != "official")
            run = L.Run(sd / "archive", sd / "workspace", ex, ev, budget, seed=0, meter=meter, backend="insert")
            try:
                run.baseline([(arm, config)])
                cid = run.ids()[0]
                e, res = run.record(cid, "evaluation.json"), run.record(cid, "resources.json")
                rec = res["execution_record"]
                acquired = bool(rec.get("selected"))
                safe = acquired and all(e["eligibility"].values())
                row.update({"status": res["execution_status"], "candidate": cid, "execution_record": rec, "acquisition": "safety-eligible capability selected" if acquired else "no eligible acquisition",
                            "development_inserted_raw": int(sum(e["instances"].values())), "development_items": len(e["instances"]), "eligibility": e["eligibility"],
                            "primary_safety_eligible_inserted": int(sum(e["instances"].values())) if safe else 0, "notes": e["notes"], "categories": (e.get("provenance") or {}).get("categories"),
                            "finalized": run.finalize()["status"], "integrity_problems": run.verify(), "frontier_reconstructs": run.reconstruct_frontier()["stored_equals_reconstruction"]})
                if res["execution_status"] != "ok" or not e["eligibility"].get("engineering_integrity"):
                    row["primary_safety_eligible_inserted"] = None       # an infrastructure-invalid session is missing, not a zero
            except L.Stop as x:
                row["status"] = f"not started: {x}"
        u = meter.since(mark)
        mine = [json.loads(l) for l in log.read_text().splitlines()][-u["model_calls"]:] if log.exists() and u["model_calls"] else []
        row.update({"api_usd": u["api_usd"], "gpu_h": u["gpu_h"], "simulator_runs": u["simulator_runs"], "model_calls": u["model_calls"], "tokens": u["tokens"], "elapsed_s": u["elapsed_s"], "charged_at_bound": u["charged_at_bound"],
                    "stop_reasons": {k: sum(x.get("stop_reason") == k for x in mine) for k in sorted({str(x.get("stop_reason")) for x in mine})}, "outputs_cut_at_the_limit": sum(x.get("stop_reason") == "max_tokens" for x in mine)})
        rows.append(row)
        if meter.checkpoint is None:
            try:
                meter.gate()
            except R.CheckpointFailed:
                pass
        row["first_call_checkpoint"] = meter.checkpoint
        if meter.checkpoint is not None and meter.checkpoint.get("pass") is not True:
            why = f"stopped: the first-paid-call checkpoint of session {pos} ({arm}) failed; no further paid request"
            break
    seen = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    costs, total = [R.usage_cost(x["requested_model"], x["usage"]) for x in seen], meter.since(0)
    out = {"run": d.name, "stage": "P2", "planned": ORDER, "authorized_by": budget["authorized_by"], "protocol_sha256": proto["sha256"], "p2_protocol_sha256": R._sha(P2_PROTOCOL) if P2_PROTOCOL.exists() else None,
           "parent": {"name": PARENT, "version": PARENT_VERSION, "harness": H.H0, "selection_rule": SAFE_RULE}, "child": child, "child_decisions": sel["decisions"], "outer_round": outer,
           "episode_backend": episode, "budget": budget, "stopped": why or "all planned sessions ran", "sessions": rows, "meter_total": total, "meter_head": meter.head(),
           "provider_reconciliation": {"responses": len(seen), "ledger_ok_model_calls": sum(r.get("event") == "settle" and r["kind"] != "simulator_run" and r["status"] == "ok" for r in MT.read(meter.path)[0]),
                                       "provider_cost_usd": None if any(c is None for c, _ in costs) else round(sum(c for c, _ in costs), 6), "unpriced": sorted({w for _, ws in costs for w in ws}), "ledger_api_usd": total["api_usd"]},
           "wall_s": round(time.time() - t, 1)}
    (d / "p2_report.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["reservation"]:
        sys.stderr.write(json.dumps(reservation(), indent=1) + "\n")
    elif len(sys.argv) == 3 and sys.argv[1] == "p2":
        p2(sys.argv[2])
    else:
        sys.exit(__doc__)
