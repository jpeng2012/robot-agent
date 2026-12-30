#!/usr/bin/env python3
"""SCALE001-M7-R1: capability record with execution-contract metadata (pure Python; no model call, no simulator).

A record describes one implementation (content-addressed) the way the existing ag007r_lifecycle entry does, plus the
contract and evidence fields M4 showed were missing. The field split follows the options vocabulary (initiation,
termination, interruption/ownership), the LongCapHarness description of a capability as primitives / state / control
logic (no code released: the idea only) and the ASPIRE practice of keeping verification evidence with the skill.

Every field is either
    {"value": ..., "basis": [{"from": <file>, "ptr": <json pointer>} | {"from": <file>, "text": <exact substring>}], "kind": "extracted" | "normalized"}
or  {"unavailable": "<why the records do not contain it>"}
"extracted" = the value is copied from the cited record. "normalized" = a short restatement whose every basis entry
is verified to exist in the cited file when the library is built. Nothing is stored without a basis.

Library membership is not runtime eligibility: runtime_eligible() is computed from the lifecycle state in a NAMED
trusted registry and is never a stored flag that an editor could set."""

SCHEMA_VERSION = "m7-capability-record/1"
FIELDS = ("identifier", "version", "implementation_sha256", "source_location", "provenance", "functional_interface", "required_observations", "supported_actions",
          "state_and_control_logic", "initiation_conditions", "termination_conditions", "ownership_semantics", "dependencies", "backend_compatibility", "resource_constraints",
          "validation_evidence", "provider_action_safety_evidence", "system_level_safety_evidence", "known_limitations", "lifecycle_status", "promotion_status")
PROVENANCE = ("autonomously_acquired", "human_authored")
EXECUTABLE_STATES = ("active",)                       # ag007r_lifecycle: only an active provider is in the agent's index
VALIDATED_STATES = ("active", "alternative")          # ag_capability_deps: what may satisfy a dependency


def unavailable(why):
    return {"unavailable": why}


def is_unavailable(f):
    return isinstance(f, dict) and set(f) == {"unavailable"}


def value(rec, field, default=None):
    f = rec["fields"][field]
    return default if is_unavailable(f) else f["value"]


def validate(rec):
    """Reasons a record is malformed (an empty list means well-formed)."""
    bad = []
    if rec.get("schema") != SCHEMA_VERSION:
        bad.append("schema")
    if not isinstance(rec.get("id"), str) or not rec.get("id"):
        bad.append("id")
    f = rec.get("fields", {})
    bad += [f"missing field {k}" for k in FIELDS if k not in f] + [f"unknown field {k}" for k in f if k not in FIELDS]
    for k, v in f.items():
        if is_unavailable(v):
            if not isinstance(v["unavailable"], str) or not v["unavailable"]:
                bad.append(f"{k}: unavailable needs a reason")
        elif not (isinstance(v, dict) and set(v) == {"value", "basis", "kind"} and v["kind"] in ("extracted", "normalized") and isinstance(v["basis"], list) and v["basis"]
                  and all(isinstance(b, dict) and "from" in b and (("ptr" in b) != ("text" in b)) for b in v["basis"])):
            bad.append(f"{k}: needs value + non-empty basis + kind, or an explicit unavailable")
    if "provenance" in f and not is_unavailable(f["provenance"]) and f["provenance"].get("value") not in PROVENANCE:
        bad.append("provenance value")
    return bad


def states(rec):
    """{registry: lifecycle state} as recorded; empty when the implementation is in no lifecycle registry."""
    return {r["registry"]: r["state"] for r in value(rec, "lifecycle_status", {}).get("registries", [])}


def runtime_eligible(rec, registry):
    """True only if the NAMED trusted registry records this implementation as active. No registry, an unknown registry
    or any other state -> False. The trusted index.json / proposal store stays the authority at execution time."""
    return bool(registry) and states(rec).get(registry) in EXECUTABLE_STATES


def validated_anywhere(rec):
    """Descriptive only (index, reference labels). Never used to admit a record for composition or execution."""
    return any(s in VALIDATED_STATES for s in states(rec).values())


def validated_in(rec, registry):
    """Validated (active or alternative) in the NAMED registry. An implementation can be active in one registry and
    superseded in another, so there is no registry-free answer."""
    return bool(registry) and states(rec).get(registry) in VALIDATED_STATES


def gaps(rec):
    return sorted(k for k, v in rec["fields"].items() if is_unavailable(v))
