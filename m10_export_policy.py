"""SCALE001-M10 C1 provenance-based experience export policy (user turn 18 A). Trusted code, CPU, standard library.

Replaces the numerical-coincidence rule of turns 15-17 (a record was quarantined when one of its numbers matched a hidden
simulator value at printed precision, and a quarantine that was not isolated withheld the collection). A legitimate
observation or estimate does not become privileged because its value matches a hidden parameter. Export is decided by
PROVENANCE: where every field of a record came from, verified, not by what its numbers happen to equal.

Permitted sources (every record field is mapped to one in FIELDS; a field not in FIELDS is refused):
  rgb                      RGB keyframes the controller received
  measured_robot_state     measured robot poses, joints, wrench, fingertip values, gripper gap, timing of observations
  commanded_motion         the command rows the controller sent
  realized_motion          commanded/realized translation and fraction, computed by trusted code from the two above
  motion_status            sanitized motion-status events and ready/homed/mode/fault, fixed vocabularies
  controller_output        the controller's decision status, action count, error flag and evidence text in its fixed
                           grammar (EVIDENCE), produced by a hashed controller under an approved deployable host
  controller_estimate      geometry estimates (src vis or dr only) and phase transitions parsed from that evidence:
                           computed exclusively from permitted observations and the controller's declared calibration
  outcome_label            the latched verdict, end reason and allowlisted peak-force band (approved turn 15)
  record_metadata          provenance, opaque id, artifact index, missing-artifact indicators (fixed vocabularies)

Prohibited (refused whatever the values): simulator ground truth by any route, hidden task parameters, oracle-derived
estimates (src=or, oracle or diagnostic hosts, controllers or stages), diagnostic and qualification artifacts,
privileged metadata (trusted vocabulary anywhere), unapproved artifact references or data sources.

Verification, per run (check_run):
  collection  the run's stage, controller (stage_raw and the executed program file), host (an approved deployable host),
              episode backend; per episode the recorder trace (schema, label, partition, backend, file sizes) and the
              C1 episode log (deployable provenance)
  record      the strict schema and artifact check (m10_experience.validate without values: schema, files, trusted
              vocabulary); the record must equal, field for field, the record re-derived by trusted code from the
              trusted trace, scorer row and episode log (so every field has its declared input provenance); the evidence
              text must match the controller grammar exactly, with the record's own controller version
  values      the trusted-value scan (seed, task parameters, official progress and metrics) still runs, as a
              DIAGNOSTIC WARNING kept on the trusted side, never as a rejection of a verified field

Classification: a refusal that indicates a prohibited source, tampering (record differs from its re-derivation), an
unknown field, privileged vocabulary or a collection-level provenance failure withholds the whole run. An unverifiable
record (evidence outside the grammar, a trusted source file missing) or a record that is not safety eligible is withheld
by itself; the agent-facing store opens only exported records, so a withheld record is unreachable from every route."""
import json
import re
import tempfile
from pathlib import Path

import m10_experience as X

VERSION = "m10-export-policy/2"                                            # /1: the value-coincidence rule (turns 15-17)
PERMITTED = ("rgb", "measured_robot_state", "commanded_motion", "realized_motion", "motion_status", "controller_output", "controller_estimate",
             "outcome_label", "record_metadata")
PROHIBITED = ("simulator ground truth (direct or indirect)", "hidden task parameters", "oracle-derived estimates", "diagnostic and qualification artifacts",
              "privileged metadata", "unapproved artifact references or data sources")
FIELDS = {
    "top": {"schema": "record_metadata", "id": "record_metadata", "provenance": "record_metadata", "outcome": "outcome_label", "phases": "controller_estimate",
            "steps": "measured_robot_state", "decisions": "controller_output", "estimates": "controller_estimate", "chunks": "commanded_motion",
            "motion_events": "motion_status", "keyframes": "rgb", "artifacts": "record_metadata", "missing": "record_metadata"},
    "provenance": {k: "record_metadata" for k in X.SPEC["provenance"]},
    "outcome": {k: "outcome_label" for k in X.SPEC["outcome"]},
    "phase": {"observation": "controller_estimate", "transition": "controller_estimate"},
    "step": {**{k: "measured_robot_state" for k in X.SPEC["step"]}, "ready": "motion_status", "homed": "motion_status", "mode": "motion_status", "fault": "motion_status"},
    "decision": {k: "controller_output" for k in X.SPEC["decision"]},
    "estimate": {k: "controller_estimate" for k in X.SPEC["estimate"]},
    "chunk": {"index": "commanded_motion", "after_observation": "commanded_motion", "rows": "commanded_motion", "status": "motion_status",
              "commanded_translation_m": "realized_motion", "realized_translation_m": "realized_motion", "realized_fraction": "realized_motion"},
    "event": {k: "motion_status" for k in X.SPEC["event"]},
    "keyframe": {k: "rgb" for k in X.SPEC["keyframe"]},
    "missing": {k: "record_metadata" for k in X.SPEC["missing"]},
}

# the evidence grammar of insert_f2/5-N (and its renamed candidates "+c<k>"): every token has a fixed form; numbers only in
# the positions the controller prints (estimate r and sigma in mm, force deltas, counters, fit quality, phase-local values)
_NUM = r"-?\d+(?:\.\d+)?"
_WORD = r"[a-z][a-z_]{0,39}"                                              # transition reasons: the record schema allows a-z and _ only
_ID = r"[a-z][a-z0-9_]{0,39}"                                             # user turn 20 D: benign identifiers with digits where no schema field forbids them
_WHY = (rf"push\d+:(?:pre|mid|fin){_NUM}mm@{_NUM}N,F={_NUM}", rf"seated_estimate:depth={_NUM}mm,F={_NUM}N", rf"abort_relief{_NUM}mm:{_ID}",
        rf"relief{_NUM}mm", r"probe\d+", _ID)
_TR = rf"P\d>P\d:{_WORD}"
EVIDENCE = re.compile(rf"f2 (?P<ver>insert_f2/5-N(?:\+c\d+)?) [0-9a-f]{{6}} k\d+ ph=P\d (?:{'|'.join(_WHY)})(?: tr={_TR}(?:;{_TR})*)? src=(?:vis|dr) "
                      rf"(?:r={_NUM},{_NUM},{_NUM} s=(?:{_NUM}|-)|note={_ID}) dF={_NUM},{_NUM},{_NUM} n=\d+,\d+,\d+,\d+(?: fit={_NUM}/\d+)?")
STAGE_LEVEL = ("collection:", "tampered:", "prohibited:", "schema:")        # prefixes of refusals that withhold the whole run


EVIDENCE_MAX = 300                                                          # m10_experience.validate: decisions[i] evidence length


def evidence_refusals(rec):
    ver = (rec.get("provenance") or {}).get("controller_version")
    out = []
    for i, d in enumerate(rec.get("decisions") or []):
        m = EVIDENCE.fullmatch(str(d.get("evidence", ""))) if len(str(d.get("evidence", ""))) <= EVIDENCE_MAX else None
        if not m:
            out.append(f"unverifiable: decisions[{i}] evidence is outside the controller grammar")
        elif m.group("ver") != ver:
            out.append(f"unverifiable: decisions[{i}] evidence names {m.group('ver')!r}, the record {ver!r}")
    return out


def _sha_file(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def provenance_of(d, raw):
    """The provenance a run's records must carry (what m10_c1.build writes)."""
    ver = re.search(r'^VERSION = "([^"]+)"', (Path(d) / "program" / "insert_f2.py").read_text(), re.M)
    return {"kind": X.DEPLOYABLE, "tier": X.TIER, "stage": raw["stage"], "collection": raw["run"], "controller_version": ver.group(1) if ver else None,
            "controller_sha256": raw["controller_sha256"], "host_sha256": raw["host_sha256"], "recorder_schema": "m9r1-trace/1", "protocol_role": "c1_deployable"}


PARTITION = "acquisition_practice"                                         # the only partition an export may come from


def collection_refusals(d, raw, req, stages, controllers):
    d, bad = Path(d), []
    prog = d / "program" / "insert_f2.py"
    if raw["stage"] not in stages:
        bad.append(f"collection: stage {raw['stage']!r} is not an approved source stage")
    if not prog.is_file() or _sha_file(prog) != raw["controller_sha256"] or raw.get("program_sha256") != raw["controller_sha256"]:
        bad.append("collection: the executed program differs from the recorded controller")
    if raw["controller_sha256"] not in controllers:
        bad.append("collection: controller is not an allowed controller")
    if raw["host_sha256"] not in req["deployable_host_sha256_allowed"]:
        bad.append("collection: host is not an approved deployable host")
    if raw.get("episode_backend") not in req["episode_backends_allowed"]:
        bad.append(f"collection: episode backend {raw.get('episode_backend')!r} is not approved")
    return bad


def source_refusals(d, raw, item):
    """The trusted sources of one episode: recorder trace and C1 episode log."""
    d, bad = Path(d), []
    tdir = d / "traces" / raw["label"]
    mf, lf = tdir / f"{item}.json", d / "trusted" / "episodes" / raw["label"] / f"{item}.json"
    if not mf.is_file() or not lf.is_file():
        return ["unverifiable: a trusted source (trace or episode log) is missing"]
    m, lg = json.loads(mf.read_text()), json.loads(lf.read_text())
    if (m.get("schema"), m.get("label"), m.get("item"), m.get("partition"), m.get("episode_backend")) != ("m9r1-trace/1", raw["label"], item, PARTITION, raw.get("episode_backend")):
        bad.append("collection: trace schema, label, item, partition or backend differs from the run")
    for name, f in (m.get("files") or {}).items():
        p = tdir / f"{item}.{name}"
        if not p.is_file() or p.stat().st_size != f.get("bytes"):
            bad.append(f"tampered: trace file {name} differs from the recorder's size")
    if (lg.get("schema"), lg.get("provenance"), lg.get("item")) != ("m10-c1-episode-log/1", "deployable", item):
        bad.append("collection: episode log is not a deployable C1 log of this item")
    return bad


def rebuild_refusals(exp_dir, d, raw, row, prov):
    """The record must equal the record trusted code derives from the trusted trace, scorer row and episode log."""
    d, exp_dir = Path(d), Path(exp_dir)
    lf = d / "trusted" / "episodes" / raw["label"] / f"{row['item']}.json"
    elog = json.loads(lf.read_text()) if lf.is_file() else None
    with tempfile.TemporaryDirectory() as t:
        try:
            eid = X.build(raw["run"], raw["label"], row["item"], d / "traces" / raw["label"], row, elog, prov, t)
        except X.ExperienceError as e:
            return [f"prohibited: {e}"[:200]]
        if eid != exp_dir.name:
            return ["tampered: the record id is not the opaque id of its episode"]
        got, want = json.loads((exp_dir / "record.json").read_text()), json.loads((Path(t) / eid / "record.json").read_text())
        bad = [f"tampered: {k} differs from its trusted derivation" for k in sorted(set(got) | set(want)) if got.get(k) != want.get(k)]
        fa, fb = exp_dir / "frames.npz", Path(t) / eid / "frames.npz"
        if fa.exists() != fb.exists() or (fa.exists() and _sha_file(fa) != _sha_file(fb)):
            bad.append("tampered: frames differ from the recorder's keyframes")
    return bad


def check_run(d, req, stages=None, controllers=None, values=None, experiences=None):
    """Every refusal and warning of one built run (collection or candidate sub-run). values: {eid: trusted values} for
    the diagnostic scan (never a refusal). experiences: [{"id", "item"}] (default: the run's collection report).
    Returns {"policy", "stage", "records": {eid: refusals}, "warnings": {eid: [...]}, "exportable": [eid]}."""
    d = Path(d)
    raw = json.loads((d / "stage_raw.json").read_text())
    exps = experiences if experiences is not None else json.loads((d / "collection_report.json").read_text())["experiences"]
    rows = {r["item"]: r for r in json.loads(Path(raw["score"]["record"]).read_text())["items"]}
    stage = collection_refusals(d, raw, req, stages or req["source_stages_allowed"], controllers or req["skill_source_sha256_allowed"])
    allowed = {"stages": stages or req["source_stages_allowed"], "controllers": controllers or req["skill_source_sha256_allowed"], "hosts": req["deployable_host_sha256_allowed"]}
    prov = provenance_of(d, raw)
    per, warn, ok = {}, {}, []
    for e in exps:
        eid, ed = e["id"], d / "experience" / e["id"]
        row = rows.get(e["item"])
        why = [f"schema: {w}" for w in (X.validate(ed, allowed) if ed.is_dir() else ["missing directory"])]
        if row is None:
            why.append("tampered: no scorer row for this experience")
        else:
            why += source_refusals(d, raw, e["item"])
            if ed.is_dir() and not any(w.startswith("unverifiable: a trusted source") for w in why):
                why += rebuild_refusals(ed, d, raw, row, prov)
        rec = json.loads((ed / "record.json").read_text()) if (ed / "record.json").is_file() else {}
        if rec:
            why += evidence_refusals(rec)
            if not rec.get("outcome", {}).get("safety_eligible"):
                why.append("not safety eligible")
            if values is not None:
                warn[eid] = [f"value coincidence (diagnostic only): {w}" for w in X.leak_refusals(rec, values.get(eid) or ()) if w.startswith("trusted value")]
        per[eid] = why
        if not why:
            ok.append(eid)
    stage += [f"{eid}: {w}" for eid, ws in per.items() for w in ws if w.startswith(STAGE_LEVEL)]
    return {"policy": VERSION, "stage": stage, "records": per, "warnings": warn, "exportable": [] if stage else ok}
