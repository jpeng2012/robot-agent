#!/usr/bin/env python3
"""SCALE001-M7-R1: purpose-scoped retrieval over the canonical capability library and dependency-contract
compatibility (pure Python; deterministic; no model call, no embedding model, no simulator).

Retrieval adapts the executable-skill retrieval of Voyager (SkillManager.retrieve_skills: top-5 by description
similarity) and the ASPIRE index-file-then-read pattern, with the embedding replaced by a deterministic token overlap
on the index description, family and recorded limitations (no code of either is used). Every call is appended to a log.

A caller must state WHY it retrieves; the purpose decides what comes back:
  research_inspection      every record (rejected, parked, superseded and human-authored ones included)
  acquisition_reference    every record, each labelled with what it may be used as (reference / negative reference)
  candidate_composition    only implementations validated (active or alternative) in the registry the caller NAMES:
                           the ag_capability_deps rule that an unvalidated candidate never satisfies a dependency.
                           No registry named -> nothing (an implementation can be superseded in one registry and
                           active in another, so there is no registry-free answer)
  runtime_execution        only implementations ACTIVE in the registry the caller names; ids only. The trusted
                           index.json and proposal store remain the execution authority: this module runs nothing.

check_dependency() compares a requirement with one record on seven dimensions and fails closed when the record does
not contain what a dimension needs. It reports; it never resolves a conflict and never edits a registry.
ag_capability_deps (frozen) is imported for its version rule and applicability rule only."""
import json
import re
import time
from pathlib import Path

import ag_capability_deps as DEPS
import m7_capability_record as CR
import m7_library as LIB

PURPOSES = ("research_inspection", "acquisition_reference", "candidate_composition", "runtime_execution")
DIMENSIONS = ("observation_schema", "action_interface", "robot_embodiment", "simulator_backend", "version", "execution_contract", "validation_status")
TOK = re.compile(r"[a-z0-9]+")


class Refused(Exception):
    pass


def tokens(s):
    return set(TOK.findall(json.dumps(s).lower() if not isinstance(s, str) else s.lower()))


class Library:
    def __init__(self, lib=None, log=None):
        self.lib = lib or LIB.load()
        self.records, self.log = self.lib["records"], Path(log) if log else None

    def _log(self, op, purpose, returned, **kw):
        if self.log:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a") as f:
                f.write(json.dumps({"t": round(time.time(), 3), "op": op, "purpose": purpose, **kw, "returned": returned}) + "\n")

    def allowed(self, rec, purpose, registry=None):
        """(allowed, label or reason)."""
        if purpose not in PURPOSES:
            raise Refused(f"unknown purpose {purpose!r}; one of {PURPOSES}")
        st = CR.states(rec)
        if purpose == "research_inspection":
            return True, "inspection"
        if purpose == "acquisition_reference":
            return True, "reference (validated in a registry)" if CR.validated_anywhere(rec) else "negative or unconfirmed reference: not validated, not executable"
        if not registry:
            return False, f"{purpose} needs the name of the trusted registry"
        if purpose == "candidate_composition":
            return (True, "validated in the named registry") if CR.validated_in(rec, registry) else (False, f"not validated in {registry} (state: {st.get(registry, 'absent')})")
        return (True, "active in the named registry") if CR.runtime_eligible(rec, registry) else (False, f"not active in {registry} (state: {st.get(registry, 'absent')})")

    def list(self, purpose, registry=None, family=None):
        ok, excluded = {}, {}
        for pid, r in self.records.items():
            if family and r["family"] != family:
                continue
            a, why = self.allowed(r, purpose, registry)
            (ok if a else excluded)[pid] = why
        self._log("list", purpose, sorted(ok), registry=registry, family=family)
        return {"allowed": ok, "excluded": excluded}

    def get(self, pid, purpose, registry=None):
        a, why = self.allowed(self.records[pid], purpose, registry)
        self._log("get", purpose, [pid] if a else [], id=pid, registry=registry)
        if not a:
            raise Refused(f"{pid}: {why}")
        return {"id": pid, "usable_as": why} if purpose == "runtime_execution" else {"usable_as": why, **self.records[pid]}

    def search(self, query, purpose, k=5, registry=None, family=None):
        """Top-k allowed records by token overlap with the query; ties by id. Deterministic."""
        q, hits = tokens(query), []
        for pid in self.list(purpose, registry, family)["allowed"]:
            r = self.records[pid]
            text = [pid, r["family"], CR.value(r, "functional_interface", ""), CR.value(r, "known_limitations", ""), CR.value(r, "state_and_control_logic", {}).get("control", "")]
            n = len(q & tokens(text))
            if n:
                hits.append((-n, pid))
        out = [{"id": pid, "overlap": -n, "family": self.records[pid]["family"], "usable_as": self.allowed(self.records[pid], purpose, registry)[1]} for n, pid in sorted(hits)[:k]]
        self._log("search", purpose, [o["id"] for o in out], query=query, registry=registry)
        return out

    def read_source(self, pid, purpose):
        """Implementation text, for reading only (inspection or acquisition reference); never for composition or runtime."""
        if purpose not in PURPOSES[:2]:
            raise Refused("source text is returned for research_inspection and acquisition_reference only")
        loc = CR.value(self.records[pid], "source_location")
        self._log("read_source", purpose, [pid] if loc else [], id=pid)
        if not loc:
            raise Refused(f"{pid}: no source location recorded")
        return (LIB.ROOT / loc).read_text()


def check_dependency(requirement, rec, context, registry=None):
    """Without a named registry the validation status is unknown and the result is incompatible.
    requirement: {"interface": "1", "ownership": mode or None, "needs_status": status or None}
    context: {"runtime_sha256", "action_layout", "embodiment", "simulator"} of the consumer.
    Returns {"compatible", "checks": {dimension: {"ok": True | False | None, "detail"}}, "missing"}; ok None = the
    record (or the context) lacks the information, which makes the result incompatible."""
    back, act = CR.value(rec, "backend_compatibility", {}), CR.value(rec, "supported_actions", {})
    fi, own, term = CR.value(rec, "functional_interface", {}), CR.value(rec, "ownership_semantics", {}), CR.value(rec, "termination_conditions", {})

    def eq(have, want, what):
        if have is None or want is None or str(have).startswith("UNAVAILABLE"):
            return {"ok": None, "detail": f"{what}: {'record' if want is not None else 'context'} has no value"}
        return {"ok": have == want, "detail": f"{what}: record {have!r}, required {want!r}"}

    c = {"observation_schema": eq(back.get("runtime_sha256_ptr"), context.get("runtime_sha256"), "runtime interface sha256"),
         "action_interface": eq(act.get("layout"), context.get("action_layout"), "action layout"),
         "robot_embodiment": eq(back.get("embodiment"), context.get("embodiment"), "embodiment"),
         "simulator_backend": eq(back.get("simulator"), context.get("simulator"), "simulator")}
    if isinstance(back.get("applicability"), dict) and not DEPS.applies(back["applicability"], context):
        c["simulator_backend"] = {"ok": False, "detail": f"recorded applicability {back['applicability']} does not cover the context"}
    have = fi.get("interface") if isinstance(fi, dict) else None
    c["version"] = eq(None if have is None else DEPS._major(have), DEPS._major(requirement.get("interface", "")) or None, "interface major version")
    mode, need = requirement.get("ownership"), requirement.get("needs_status")
    modes, statuses = own.get("evaluated_modes"), term.get("runtime_statuses_allowed")
    if mode is None and need is None:
        c["execution_contract"] = {"ok": None, "detail": "the requirement states no ownership mode or termination status"}
    elif not isinstance(modes, dict) or not isinstance(statuses, list):
        c["execution_contract"] = {"ok": None, "detail": "the record has no ownership or termination metadata"}
    else:
        bad = ([f"ownership mode {mode!r} not among the evaluated modes {sorted(modes)}"] if mode and mode not in modes else []) + \
              ([f"termination status {need!r} not among {statuses}"] if need and need not in statuses else []) + \
              (["ownership 'continuation' requires the provider status 'completed'"] if mode == "continuation" and "completed" not in statuses else [])
        c["execution_contract"] = {"ok": not bad, "detail": "; ".join(bad) or f"mode {mode!r} evaluated; statuses {statuses}"}
    c["validation_status"] = {"ok": CR.validated_in(rec, registry) if registry else None,
                              "detail": f"registry {registry!r}; states {CR.states(rec) or 'unregistered'}; promotion {CR.value(rec, 'promotion_status')!r}"}
    return {"compatible": all(v["ok"] is True for v in c.values()), "checks": c, "missing": [d for d in DIMENSIONS if c[d]["ok"] is None]}
