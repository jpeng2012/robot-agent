#!/usr/bin/env python3
"""SCALE001-M10 C1 Arm C: oracle-assisted acquisition, stage c1_orc1, run m10c1_orc1 (user turn 30). A scientific ablation,
isolated from the primary independent-discovery experiment. IMPLEMENTED, NOT RUN: run() needs the user's written
authorization record and the user's written acceptance of a certificate for this stage.

Differences from the primary session (m10_acq.Session through m10_c1.run_acq), all of them:
  1. the first message ends with the approved oracle block (docs/scale001/m10/c1/orc1/oracle_block.txt);
  2. at most 2 candidates, 12 episodes and 8 model requests (the system text states these numbers instead of 4 and 20);
  3. its own stage name, run root (m10_c1.QUARANTINE), authorization and certificate.
The session, request serialization, model, views, admission, host, scoring and adaptation seeds are the primary ones, imported.

Isolation: the stage is registered here only, so the primary runner does not know it; the primary export policy allows
c1_collect12 and c1_collect8 only; m10_c1.promotion_refusal refuses every candidate of this arm.

  .venv/bin/python m10_orc.py manifest | request | accept-certificate <user ...> <decision> | run"""
import hashlib
import json
import sys
import time
from pathlib import Path

import m10_acq as A
import m10_c1 as C
import m8_meter as MT

ROOT = Path(__file__).resolve().parent
DOCS = C.DOCS / "orc1"
STAGE, RUN, COLLECTIONS = "c1_orc1", "m10c1_orc1", ",".join(C.ACQ_COLLECTIONS)
BLOCK = DOCS / "oracle_block.txt"
AUTH = DOCS / "c1_orc1_authorization.json"
CERT = DOCS / "c1_orc1_host_compatibility_certificate.json"               # exists only after the user's written acceptance
CERT_PROPOSAL = DOCS / "c1_orc1_host_compatibility_certificate_proposal.json"
LIMITS = {"max_requests": 8, "max_candidates": 2, "max_episodes": 12}
CFG = {**A.CFG, **LIMITS}
CAPS = {"sessions": 1, "api_usd_cap": 3.0, "model_requests_cap": 8, "candidate_revisions_cap": 2, "simulator_runs_cap": 12, "gpu_h_cap": 2.7, "storage_gb_cap": 0.18,
        "training": False, "downloads": 0}
C.STAGES.setdefault(STAGE, {**C.STAGES["c1_acq1"], "episodes": LIMITS["max_episodes"], "candidates": LIMITS["max_candidates"]})


def _swap(text, pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise ValueError(f"the primary system text changed: {old!r}")
        text = text.replace(old, new)
    return text


SYSTEM = _swap(A.SYSTEM, (("one of your 4 revisions", "one of your 2 revisions"), ("- Limits: 4 candidate revisions, 20 model requests", "- Limits: 2 candidate revisions, 8 model requests")))
assert len(SYSTEM) <= len(A.SYSTEM)                                        # the session's size estimates use the primary text: still an upper bound


def h(x):
    return hashlib.sha256(x.encode()).hexdigest()


def kickoff(primary):
    return primary + "\n\n" + BLOCK.read_text().rstrip("\n")


def storage_bytes():
    n = LIMITS["max_episodes"]
    return (n * (C.EPISODE_HARD_BYTES + C.STORAGE["record_reserve_bytes"] + C.EXPERIENCE_EPISODE_BYTES)
            + LIMITS["max_candidates"] * (C.STORAGE["after_bytes"] + C.STAGE_FILES_BYTES) + C.ACQ_SESSION_BYTES)


def cert_fields():
    return {"stage": STAGE, "run": RUN, "host_sha256": C._sha(C.HOST_FILE), "supervise_module_sha256": C._sha(C.SUPERVISE_FILE), "controller_sha256": C._sha(C.CONTROLLER),
            "base_certificate_sha256": C._sha(C.CERT) if C.CERT.exists() else None, "proposal_sha256": C._sha(CERT_PROPOSAL) if CERT_PROPOSAL.exists() else None}


def certificate_refusal():
    """The c1_acq1 certificate covers one c1_acq1 session and says it does not transfer; this stage needs its own."""
    if not CERT.exists():
        return [f"{CERT.name} does not exist (the c1_acq1 certificate does not transfer to another stage; the user's written acceptance is required)"]
    c, want = json.loads(CERT.read_text()), cert_fields()
    return [f"c1_orc1 certificate {k} differs" for k in want if c.get(k) != want[k]] + ([] if c.get("accepted") is True and "user" in str(c.get("accepted_by", "")) else ["c1_orc1 certificate accepted, accepted_by"])


def accept_certificate(accepted_by, decision):
    """CPU, once, only on the user's written acceptance."""
    if CERT.exists():
        sys.exit(f"{CERT.name} exists; it is never rewritten")
    if "user" not in str(accepted_by) or not str(decision).strip() or not CERT_PROPOSAL.exists():
        sys.exit("name the user's acceptance; the proposal must exist")
    prop = json.loads(CERT_PROPOSAL.read_text())
    if any(prop["fields"].get(k) != v for k, v in cert_fields().items() if k != "proposal_sha256"):
        sys.exit("the proposal does not describe the current files; nothing was written")
    CERT.write_text(json.dumps({**cert_fields(), "scope": prop["scope"], "limitations": prop["limitations"], "accepted": True, "accepted_by": accepted_by, "decision": decision,
                                "t": round(time.time(), 1)}, indent=1) + "\n")
    return {"certificate_sha256": C._sha(CERT)}


def manifest(inp):
    """Everything the session depends on, by hash: the primary launch manifest (unchanged files) plus this arm's part."""
    m = C.launch_manifest(COLLECTIONS, inp)
    return json.loads(json.dumps({"primary": m, "arm_c": {
        "stage": STAGE, "run": RUN, "collections": COLLECTIONS, "m10_orc_sha256": C._sha(Path(__file__)), "oracle_block_sha256": C._sha(BLOCK), "system_sha256": h(SYSTEM),
        "first_message_sha256": h(kickoff(inp["kickoff"])), "cfg": CFG, "caps": CAPS, "storage_worst_case_bytes": storage_bytes(), "quarantine_root": str(C.QUARANTINE.relative_to(ROOT.parent)),
        "certificate_proposal_sha256": C._sha(CERT_PROPOSAL) if CERT_PROPOSAL.exists() else None}}))


def authorization_refusal(a, inp):
    want = {**CAPS, "stage": STAGE, "run": RUN, "collection_run": COLLECTIONS, "promotion_eligible": False, "oracle_disclosure_approved": True, "launch_manifest": manifest(inp)}
    bad = [k for k, v in want.items() if a.get(k) != v]
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")) or not a.get("prices_verified_on"):
        bad.append("authorized, authorized_by, prices_verified_on")
    if storage_bytes() > CAPS["storage_gb_cap"] * 1e9:
        bad.append("storage worst case above the cap")
    return bad


def run(transport=None, score=None):
    """The paid Arm C session. Every check runs before the run directory is created; a refusal creates nothing.
    transport and score are for the CPU tests; the CLI passes neither."""
    import acquisition_harness_v2 as H
    if not AUTH.exists():
        sys.exit("no c1_orc1 authorization record; nothing was run")
    a, d = json.loads(AUTH.read_text()), C.QUARANTINE / RUN
    inp, bad = C.acq_inputs(COLLECTIONS)
    bad = bad + C.prerequisites("c1_acq1") + C.certificate_refusal() + certificate_refusal() + (authorization_refusal(a, inp) if inp else [])   # same frozen controller and seed protocol as c1_acq1
    if bad:
        sys.exit(f"no valid c1_orc1 authorization or prerequisite ({'; '.join(bad)}); nothing was run")
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    d.mkdir(parents=True)
    (d / "QUARANTINE.json").write_text(json.dumps({"stage": STAGE, "oracle_assisted": True, "promotion_eligible": False, "agent_store_eligible": False}, indent=1) + "\n")
    (d / "launch_manifest.json").write_text(json.dumps(a["launch_manifest"], indent=1) + "\n")
    meter = MT.Meter(d / "api_meter.jsonl", {"authorized_by": a["authorized_by"], "api_usd": CAPS["api_usd_cap"], "gpu_h": 0.0, "simulator_runs": 0}, disk_paths=[d])
    inner = C.acq_step(meter, CFG, transport or H.claude_step_v2(CFG, d / "provider_log.jsonl"))
    sess = A.Session(d / "session", inp["store"], score or (lambda k, src: C.acq_score(d, k, src, a["authorized_by"], stage=STAGE)),
                     lambda system, messages, tools, plan: inner(SYSTEM, messages, tools, plan), cfg=LIMITS)
    try:
        sess.run(kickoff(inp["kickoff"]))
    finally:
        f = d / "session" / "session_record.json"
        rec = json.loads(f.read_text()) if f.exists() else {"end": "no session record"}
        rec.update(stage=STAGE, oracle_assisted=True, promotion_eligible=False, api_meter_total=meter.since(0), api_meter_head=meter.head(), store_value_warnings=inp["store"].warnings)
        f.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    return rec


if __name__ == "__main__":
    cmd = sys.argv[1:] or ["help"]
    if cmd == ["manifest"]:
        i, b = C.acq_inputs(COLLECTIONS)
        print(json.dumps(manifest(i) if i else {"refused": b}, indent=1))
    elif cmd == ["request"]:
        print(json.dumps({**CAPS, "storage_worst_case_bytes": storage_bytes()}, indent=1))
    elif cmd[0] == "accept-certificate" and len(cmd) == 3:
        print(json.dumps(accept_certificate(cmd[1], cmd[2]), indent=1))
    elif cmd == ["run"]:
        print(json.dumps(run(), indent=1, default=str))
    else:
        print(__doc__)
