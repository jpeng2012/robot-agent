#!/usr/bin/env python3
"""SCALE001-M8-P3: a second autonomous methodology modification, proposed after the results of the first
(docs/scale001/m8r1/p3_protocol.json). PREPARED, NOT AUTHORIZED: `p3a` and `p3b` refuse without their own
authorization record (p3a_authorization.json / p3b_authorization.json), which only the user writes.

P3 reuses P2 as it is (m8_p2.py is imported and not changed): the approved request setting (split, session_cfg), the
common safety predicate, score feedback and selection (record_problems, SafeFeedbackHost, SafeExecutor) and the
context checks (build_context). What P3 sets, all of it fixed before the proposer round:

  parent    lean_safe_16, the child of P2, read from the file the P2 proposer wrote (its hash is checked). An
            exploratory lineage decision: P2 did not show it to be better than H0-Safe.
  child     the first proposal, in the proposer's own order, that passes admission and differs from THAT parent in
            its normal form or its output limit. A proposal may keep, reverse or revise any setting of the parent.
  stages    P3-A: one proposer round, then child (position 1), parent (position 2).
            P3-B: parent (position 3), child (position 4), with the child P3-A recorded. P3-B starts only when the
            P3-A record is engineering-valid; no insertion count or eligibility result is read for that decision.

  .venv/bin/python m8_p3.py reservation        the reservation arithmetic of both stages (nothing is started)
  .venv/bin/python m8_p3.py p3a <run_name>     P3-A; needs p3a_authorization.json
  .venv/bin/python m8_p3.py p3b <run_name>     P3-B; needs p3b_authorization.json naming the P3-A run and its report"""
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
import m8_p2 as P2
import m8_real as R
import m8_sandbox as SB

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m8r1"
P3_PROTOCOL = DOCS / "p3_protocol.json"
AUTH = {"p3a": DOCS / "p3a_authorization.json", "p3b": DOCS / "p3b_authorization.json"}
PARENT = "lean_safe_16"
PARENT_FILE = DOCS / "p2_run1/outer/proposals/lean_safe_16/harness.json"                # as the P2 proposer wrote it
PARENT_FILE_SHA256 = "7088ed6069b737090006d4540c313e2781796b364c9a9dad60969b184de39c84"
PARENT_VERSION = "lean_safe_16/p2"
ARCHIVED = ("h0", "h1", "h0_safe", "lean_safe_16", "lean_safe_12", "lean_safe_16_short", "budget_robust", "budget_robust_retr", "budget_robust_short")   # names already in the methodology archive
STAGES = {"p3a": [{"position": 1, "arm": "child"}, {"position": 2, "arm": "parent"}], "p3b": [{"position": 3, "arm": "parent"}, {"position": 4, "arm": "child"}]}
PROPOSER_CFG = dict(P2.PROPOSER_CFG)
SESSION_LABEL = "p3"


def parent():
    """The frozen P3 parent -> (harness, request). The file must be the one P2 recorded."""
    if R._sha(PARENT_FILE) != PARENT_FILE_SHA256:
        raise ValueError("the P3 parent file differs from the child P2 recorded")
    return P2.split(json.loads(PARENT_FILE.read_text()))


def session_cfg(request):
    return {**P2.session_cfg(request), "label_prefix": SESSION_LABEL}


def substantive(harness, request):
    """Deterministic: the proposal's normal form differs from the parent's, or it chooses another approved output limit."""
    ph, pr = parent()
    return H.sha(H.normal(harness)) != H.sha(H.normal(ph)) or request != pr


# ------------------------------------------------------------------ the outer round: context, proposer, child
SYSTEM = """You improve an ACQUISITION METHODOLOGY: the configuration under which a coding agent, in one session with a
fixed budget, writes and refines a robot capability (peg insertion) from four practice items. You do not write the
capability and you must not prescribe an insertion algorithm. You work in a sandbox with one tool, run_python; your
working directory is your workspace.

THIS IS A SECOND GENERATION. An earlier round of this same task proposed a methodology, {parent}, and it was run in two
sessions against two sessions of its own parent, h0_safe. Those results are in front of you. What counts is the
acquisition result: the number of the 12 unseen development items the session's selected capability inserts, counted
only when that capability is safety-eligible on them. Using less money or fewer tokens is not the aim in itself.

READ FIRST (read-only, under ./context):
- context.json: the index, the parent's full configuration, the editable surface, what was withheld.
- measured_evidence.json: measurements per session for every earlier session (P0, P1, P2) and across them.
- records/analysis/generation_1.json: each prediction the first-generation proposer made, set against what was
  measured, and what remains unknown.
- records/proposal_rounds/: every proposal of both earlier rounds as it was written, with its hypothesis, the
  admission decisions and the first-generation proposer's own closing summary.
- records/methodologies/: the configuration of every methodology that has been run.
- records/version_differences/<session>.json: what the agent changed from each saved version to the next.
- experience/<session>/: harness.json, evaluation.json (trusted development evaluation), resources.json and
  traces/session.jsonl (the projected session: every request, tool call, saved program and score feedback).

THE PARENT is {parent} (its harness and request setting are in context.json). Making it the parent is an exploratory
choice of lineage; the records do not show it to be better than h0_safe. One rule is fixed for every session and you
cannot change it: only versions whose practice score shows no safety failure (arm collision, a peak force above 60 N,
an unvalidated command) and valid evidence can be selected, each score result tells the agent whether that version is
eligible, and if none qualifies the session has acquired nothing.

PROPOSE at most {max_candidates} candidates, IN YOUR ORDER OF PREFERENCE: the first one that is admitted is the one that
will be run, in two sessions, against two sessions of the parent. You decide what to change: you may keep, reverse or
revise any setting of the parent, including its texts and its output limit. For each candidate write
<name>/harness.json in your workspace: the COMPLETE configuration (nothing is inherited from the parent; a key you
leave out has its baseline value), a JSON object using ONLY these keys: {keys}. Text keys have length limits
({text_keys}); search_policy may only LOWER a limit ({limits}); retrieval.levels come from {levels}; request may be
{"max_output_tokens": N} with N one of {output_limits} (the per-request output limit, 24000 when left out; the trusted
host reserves N output tokens before every request, and a reply cut off at the limit is lost work). Then write
pending_eval.json: {"candidates": [{"name", "hypothesis", "axis", "parent", "harness": "<name>/harness.json"}]} with a
falsifiable one-sentence hypothesis, axis "exploit" or "explore", and parent = "{parent}". A name is a new lower-case
identifier. A candidate directory may hold harness.json and nothing else.

WHAT IS REFUSED: any other key or value; text that names credentials, restricted simulator fields or held-out data; a
name already used by an earlier methodology or proposal; a configuration that changes nothing relative to the parent.
You cannot change the model, the cost ceiling, prices, the tools, the scoring, the evaluation items, the safety limits
or the selection rule, and no file outside your workspace exists for you. You have {max_turns} turns and ${max_cost} of
model usage for this round. Call finish when your files are written."""


class P3Proposer(SB.SandboxedProposer):
    name = "sandboxed coding-agent proposer (P3)"

    def system(self, index):
        e = index["editable_surface"]
        kw = {"parent": PARENT, "max_candidates": P2.MAX_PROPOSALS, "keys": ", ".join(sorted(list(e["text_keys"]) + ["retrieval", "context", "search_policy", "contract_proposal", "request"])),
              "text_keys": ", ".join(f"{k} <= {n}" for k, n in sorted(e["text_keys"].items())), "limits": ", ".join(f"{k} <= {n}" for k, n in sorted(e["limit_keys_max"].items())),
              "levels": ", ".join(e["retrieval_levels"]), "output_limits": ", ".join(map(str, P2.OUTPUT_LIMITS)), "max_turns": self.cfg["max_turns"], "max_cost": f"{self.cfg['max_cost_usd']:.2f}"}
        text = SYSTEM
        for k, v in kw.items():
            text = text.replace("{" + k + "}", str(v))
        return text


def build_context(dest, sources, evidence, records):
    """The P2 context builder with its checks, for the P3 snapshot: experience/ and measured_evidence.json as before,
    and the snapshot's record tree (methodologies, proposal rounds, version differences, analysis) under records/."""
    dest = Path(dest)
    index = P2.build_context(dest, sources, evidence, records)
    if (dest / "earlier_proposals").exists():
        (dest / "earlier_proposals").rename(dest / "records")
    ph, pr = parent()
    index = {**index, "version": "m8-p3/1", "generation": 2, "suggested_parent": PARENT, "withheld": [{**w, "file": w["file"].replace("earlier_proposals/", "records/", 1)} for w in index["withheld"]],
             "parent": {"name": PARENT, "version": PARENT_VERSION, "harness": ph, "request": pr, "selection_rule": P2.SAFE_RULE, "its_own_parent": P2.PARENT,
                        "lineage_note": "exploratory: the parent of this round is the first-generation child; it has not been shown to be better than h0_safe"}}
    (dest / "context.json").write_text(json.dumps(index, indent=1) + "\n")
    return index


def admit(it_dir, c):
    """One proposal -> (harness, request), or an exception naming the refusal. The checks of m8_p2.admit with the
    parent fixed to the P3 parent."""
    import m8_loop as L
    it_dir = Path(it_dir)
    if not isinstance(c, dict) or set(c) != {"name", "hypothesis", "axis", "parent", "harness"} or not all(isinstance(v, str) for v in c.values()):
        raise H.Invalid("proposal: exactly name, hypothesis, axis, parent, harness (strings)")
    if not H.ID.match(c["name"]) or L.RESERVED.search(c["name"]) or B.scan_text(c["name"]) or c["name"] in ARCHIVED:
        raise H.Invalid("proposal: name (a new lower-case identifier of at most 58 characters, no reserved word, not an archived methodology)")
    if not c["hypothesis"].strip() or len(c["hypothesis"]) > 1000 or not c["axis"].strip() or len(c["axis"]) > 40 or B.scan_text(c["hypothesis"] + " " + c["axis"]):
        raise H.Invalid("proposal: name / hypothesis / axis")
    if c["harness"] != f"{c['name']}/harness.json":
        raise B.BoundaryError("harness: must be exactly <name>/harness.json")
    if c["parent"] != PARENT:
        raise H.Invalid(f"parent: must be {PARENT}")
    raw = B.read_small(it_dir / c["harness"], it_dir, P2.MAX_FILE_BYTES)
    p = B.inside(it_dir / c["harness"], it_dir)
    if ROOT in it_dir.resolve().parents and not I.is_mutable(p):
        raise B.BoundaryError("harness: outside the mutable candidate directory")
    extra = sorted(str(f.relative_to(p.parent)) for f in p.parent.rglob("*") if f != p)
    if extra:
        raise B.BoundaryError(f"candidate directory holds {len(extra)} entr{'y' if len(extra) == 1 else 'ies'} outside the editable surface")
    harness, request = P2.split(json.loads(raw.decode("utf-8")))
    if not substantive(harness, request):
        raise H.Invalid("functionally unchanged: the same configuration as the parent")
    return harness, request


def child_selection(it_dir):
    """The frozen rule: the proposals in the order of pending_eval.json; the first that admit() accepts is the child.
    Every decision is recorded; nothing downstream (no score, no result) enters it."""
    it_dir, rows, child = Path(it_dir), [], None
    try:
        pend = json.loads(B.read_small(it_dir / "pending_eval.json", it_dir, P2.MAX_FILE_BYTES).decode("utf-8"))["candidates"]
        if not isinstance(pend, list) or len(pend) > P2.MAX_PROPOSALS:
            raise H.Invalid(f"pending_eval.json: a list of at most {P2.MAX_PROPOSALS} candidates")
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
            child = {"name": name, "hypothesis": c["hypothesis"], "axis": c["axis"], "parent": PARENT, "harness": harness, "request": request, "harness_sha256": H.sha(harness), "normal_sha256": H.sha(H.normal(harness)),
                     "file_sha256": R._sha(it_dir / c["harness"])}
    return {"child": child, "decisions": rows}


# ------------------------------------------------------------------ the stages
def reservation(proto=None):
    """The reservation arithmetic of both stages, from the same objects they run (nothing is started)."""
    p1 = R.p1_reservation(2, proto)
    per, need, worst = p1["per_session"], p1["per_session"]["needed_free_to_start_a_session"], p1["per_session"]["worst_case_charge"]
    two = {k: round(worst[k] + need[k], 6) for k in MT.LIMITED}
    out = PROPOSER_CFG["max_cost_usd"]
    return {"per_session": per, "needed_free_to_start_a_session": need, "output_part_of_every_request_bound_usd": P2.reservation(proto)["output_part_of_every_request_bound_usd"],
            "p3a": {"outer_round_api_usd": out, "sessions": 2, "stage_api_usd_cap": round(out + 2 * need["api_usd"], 2), "guarantees_both_sessions_in_every_case": {"api_usd": round(out + two["api_usd"], 6), "gpu_h": two["gpu_h"], "simulator_runs": two["simulator_runs"]}},
            "p3b": {"outer_round_api_usd": 0.0, "sessions": 2, "stage_api_usd_cap": round(2 * need["api_usd"], 2), "guarantees_both_sessions_in_every_case": two},
            "second_session_starts_when": "the first session's charges + needed_free_to_start_a_session fit under the stage cap: for a GPU cap G the first session may charge at most G - %s GPU-h" % need["gpu_h"],
            "rule": "the outer round is reserved request by request inside its own allowance; a session starts only if charges so far + needed_free_to_start_a_session fit under the stage cap; inside it every operation is reserved at its bound before it starts"}


def implementation():
    """sha256 of the files that define P3's behaviour beyond the frozen ones (recorded in the P3 protocol)."""
    return {f: R._sha(ROOT / f) for f in ("m8_p3.py", *P2.implementation())}


def p3a_engineering_valid(rep, allow_fake=False):
    """Why a P3-A report does not permit P3-B: engineering validity only. No insertion count, score or safety result is read."""
    out = []
    if rep.get("stage") != "P3-A" or rep.get("stopped") != "all planned sessions ran" or (rep.get("episode_backend") != "official" and not allow_fake):
        out.append("P3-A did not run all its planned sessions on the official backend")
    c = rep.get("child") or {}
    if not c or H.sha(c.get("harness")) != c.get("harness_sha256"):
        out.append("no recorded child, or it differs from its hash")
    if [(s.get("position"), s.get("arm")) for s in rep.get("sessions", [])] != [(s["position"], s["arm"]) for s in STAGES["p3a"]]:
        out.append("sessions differ from the P3-A plan")
    for s in rep.get("sessions", []):
        if s.get("status") != "ok" or not (s.get("eligibility") or {}).get("engineering_integrity") or (s.get("first_call_checkpoint") or {}).get("pass") is not True or s.get("integrity_problems") or s.get("finalized") != "complete":
            out.append(f"session {s.get('position')} is not engineering-valid")
    rec = rep.get("provider_reconciliation") or {}
    if rec.get("provider_cost_usd") is None or abs(rec["provider_cost_usd"] - rec.get("ledger_api_usd", -1)) > 1e-6 or (rep.get("meter_total") or {}).get("not_ok"):
        out.append("accounting does not reconcile")
    return out


def _gate(stage, run_name):
    d, auth = R.OUT / run_name, AUTH[stage]
    try:
        factory, a = R.paid_step(auth, d / "provider_usage.jsonl")
    except PermissionError:
        sys.exit(f"no paid authorization record ({auth.name}: authorized, authorized_by, api_usd_cap, gpu_h_cap, simulator_runs_cap, protocol_sha256, p3_protocol_sha256, run); nothing was run")
    proto = IN.protocol()
    if a.get("protocol_sha256") != proto["sha256"] or "NOT FROZEN" in proto.get("status", ""):
        sys.exit("P3 needs the frozen protocol whose sha256 the authorization names; nothing was run")
    if not P3_PROTOCOL.exists() or a.get("p3_protocol_sha256") != R._sha(P3_PROTOCOL) or a.get("run") != run_name:
        sys.exit("the P3 authorization must name this run and the sha256 of the P3 protocol; nothing was run")
    plan = json.loads(P3_PROTOCOL.read_text())
    if "NOT FROZEN" in plan.get("status", "") or plan["implementation_sha256"] != implementation():
        sys.exit("the P3 protocol is not frozen, or the implementation differs from the one it records; nothing was run")
    if float(a["api_usd_cap"]) > reservation(proto)[stage]["stage_api_usd_cap"] + 1e-9:
        sys.exit(f"{stage} is capped at ${reservation(proto)[stage]['stage_api_usd_cap']:.2f}; nothing was run")
    if Path(auth).resolve() != (ROOT / "docs/scale001/m8r1" / f"{stage}_authorization.json").resolve():
        sys.exit(f"only the authorization record at docs/scale001/m8r1/{stage}_authorization.json can start the installed simulator; nothing was run")
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    budget = {"authorized_by": a["authorized_by"], "api_usd": float(a["api_usd_cap"]), "gpu_h": float(a["gpu_h_cap"]), "simulator_runs": int(a["simulator_runs_cap"])}
    return d, a, proto, plan, budget, factory


def _say(out):
    sys.stderr.write(json.dumps({"stage": out["stage"], "stopped": out["stopped"], "child": out["child"] and out["child"]["name"],
                                 "sessions": [{k: x.get(k) for k in ("position", "arm", "status", "primary_safety_eligible_inserted", "api_usd", "gpu_h")} for x in out["sessions"]],
                                 "meter_total": out["meter_total"], "provider_reconciliation": out["provider_reconciliation"]}, indent=1, default=str)[:4000] + "\n")


def p3a(run_name):
    d, a, proto, plan, budget, factory = _gate("p3a", run_name)
    e = plan["proposer_evidence"]
    _say(_stage(d, "p3a", proto, budget, factory, workspace=ROOT / "m8_candidates" / run_name, sources=[(s["name"], ROOT / s["candidate_dir"]) for s in e["sessions"]], evidence=ROOT / e["measured_evidence"], records=ROOT / e["records"]))


def p3b(run_name):
    d, a, proto, plan, budget, factory = _gate("p3b", run_name)
    f = R.OUT / str(a.get("p3a_run")) / "p3_report.json"
    if not a.get("p3a_run") or not f.exists() or a.get("p3a_report_sha256") != R._sha(f):
        sys.exit("the P3-B authorization must name the P3-A run and the sha256 of its report; nothing was run")
    rep = json.loads(f.read_text())
    why = p3a_engineering_valid(rep)
    if why:
        sys.exit(f"P3-A is not an engineering-valid basis for P3-B ({'; '.join(why)}); nothing was run")
    c = rep["child"]
    harness, request = P2.split({**c["harness"], "request": c["request"]})
    if not substantive(harness, request):
        sys.exit("the recorded child is not a modification of the parent; nothing was run")
    _say(_stage(d, "p3b", proto, budget, factory, child={**c, "harness": harness, "request": request}, p3a={"run": a["p3a_run"], "report_sha256": a["p3a_report_sha256"]}))


def _stage(d, stage, proto, budget, factory, workspace=None, sources=None, evidence=None, records=None, child=None, p3a=None, episode="official"):
    """One P3 stage. `episode="fake"` (tests only) runs the same path on the CPU stand-in episodes with a scripted model."""
    import m8_loop as L
    order = STAGES[stage]
    need = reservation(proto)["needed_free_to_start_a_session"]
    if any(need[k] > budget[k] + 1e-9 for k in MT.LIMITED):
        sys.exit(f"one session needs {need} free, the authorization gives {({k: budget[k] for k in MT.LIMITED})}; nothing was run")
    d = Path(d)
    ph, pr = parent()
    meter = R.CheckpointMeter(d / "meter.jsonl", budget, disk_paths=[d])
    log = d / "provider_usage.jsonl"
    sealed = {str(f): R._sha(f) for f in [*IN.EVAL_FILES, Path(proto["path"]), AUTH[stage], P3_PROTOCOL, PARENT_FILE, Path(__file__).resolve(), ROOT / "m8_p2.py", ROOT / "m8_real.py", ROOT / "m8_meter.py", ROOT / "m8_loop.py",
                                          ROOT / "m8_harness.py", ROOT / "m8_boundary.py", ROOT / "m8_sandbox.py", IN.DOCS / "insert_h0_config_manifest.json", H.EXP.OUT] if Path(f).exists()}
    t, why, rows, outer, sel = time.time(), None, [], None, {"child": child, "decisions": []}
    if stage == "p3a":                                                # one proposer round; its first request is the first paid request of the stage
        it_dir = Path(workspace) / "iter001"
        shutil.rmtree(it_dir, ignore_errors=True)
        it_dir.mkdir(parents=True)
        index = build_context(it_dir / "context", sources, evidence, records)
        meter.armed_at, meter.checkpoint = meter.mark(), None
        meter.check = R.first_call_check(meter, log, budget["api_usd"], sealed, meter.mark(), 0, "outer/first_call_checkpoint.json")
        (d / "outer").mkdir(parents=True, exist_ok=True)
        prop = P3Proposer(meter, factory({**SB.DEFAULTS, **PROPOSER_CFG}), d / "outer/proposer", cfg=PROPOSER_CFG)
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
        if meter.checkpoint is not None and meter.checkpoint.get("pass") is not True:
            why = "stopped: the first-paid-call checkpoint of the outer round failed; no further paid request"
        else:
            sel = child_selection(it_dir)
            if sel["child"] is None:
                why = "stopped: no substantive proposal passed admission; no child exists and none is constructed"
        (d / "outer/child_selection.json").write_text(json.dumps({"rule": "first admitted substantive proposal in the proposer's own order", "parent": PARENT, **sel}, indent=1) + "\n")
        child = sel["child"]
    items = IN.items("acquisition_practice", proto)
    arms = {"parent": (ph, pr)} | ({"child": (child["harness"], child["request"])} if child else {})
    for s in order if why is None else []:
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
        acq = lambda cid, sd=sd: P2.SafeFeedbackHost(IN.ToolHost("acquisition_practice", sd / "records/acquisition" / cid, sd / "evidence/acquisition_practice", proto=proto["path"], label=cid, episode=episode), items, proto, episode != "official")  # noqa: E731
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
            ex = P2.SafeExecutor("insert", meter, factory, acq, sd / "sessions", items, items, cfg=session_cfg(request), records=lambda cid, sd=sd: sd / "records/acquisition" / cid, proto=proto, allow_fake=episode != "official")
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
    out = {"run": d.name, "stage": {"p3a": "P3-A", "p3b": "P3-B"}[stage], "planned": order, "authorized_by": budget["authorized_by"], "protocol_sha256": proto["sha256"], "p3_protocol_sha256": R._sha(P3_PROTOCOL) if P3_PROTOCOL.exists() else None,
           "parent": {"name": PARENT, "version": PARENT_VERSION, "harness": ph, "request": pr, "file_sha256": PARENT_FILE_SHA256, "selection_rule": P2.SAFE_RULE}, "child": child, "child_decisions": sel["decisions"], "outer_round": outer,
           "continues": p3a, "episode_backend": episode, "budget": budget, "stopped": why or "all planned sessions ran", "sessions": rows, "meter_total": total, "meter_head": meter.head(),
           "provider_reconciliation": {"responses": len(seen), "ledger_ok_model_calls": sum(r.get("event") == "settle" and r["kind"] != "simulator_run" and r["status"] == "ok" for r in MT.read(meter.path)[0]),
                                       "provider_cost_usd": None if any(c is None for c, _ in costs) else round(sum(c for c, _ in costs), 6), "unpriced": sorted({w for _, ws in costs for w in ws}), "ledger_api_usd": total["api_usd"]},
           "wall_s": round(time.time() - t, 1)}
    (d / "p3_report.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["reservation"]:
        sys.stderr.write(json.dumps(reservation(), indent=1) + "\n")
    elif len(sys.argv) == 3 and sys.argv[1] in ("p3a", "p3b"):
        {"p3a": p3a, "p3b": p3b}[sys.argv[1]](sys.argv[2])
    else:
        sys.exit(__doc__)
