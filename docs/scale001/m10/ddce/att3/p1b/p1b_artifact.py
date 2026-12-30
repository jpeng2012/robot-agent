"""ATT3-P1b capability artifacts: schema validation, semantic checks, lifecycle and registry (pure Python).

Schema validation. `jsonschema` is not installed in any interpreter on this machine and installing it is not
authorized, so `validate` implements JSON Schema draft 2020-12 for exactly the keywords the artifact schema uses
(type, enum, const, required, properties, additionalProperties, items, minItems, maxItems, minimum, minLength,
pattern, $ref to #/$defs, $defs, anyOf, allOf, if/then, and the annotations). `schema_problems` refuses any schema
that uses another keyword, so the subset cannot silently ignore a constraint. The full meta-schema check needs the
reference implementation (decision D12: install `jsonschema` in a project environment).

Semantic checks beyond the schema: the implementation hash matches the code, no protected token (case labels, task
ids, seeds of every panel) appears in the record or the code, preconditions read run-time fields only.

Lifecycle (existence rules, protocol §7): generated -> validated -> development_effective -> transfer_confirmed ->
retained; any state -> rejected. development_effective needs a development result complete in every repeat, beyond
the library, safe, no regression, no goal lost; transfer_confirmed needs the same on an agent_unexposed or held-out
case; retained (an ACQUIRED capability) needs a held-out result and is outside P1b (P1c).

Registry: `ag007r_lifecycle` unchanged (add_provider, promote with hash checks, byte-exact rollback)."""
import copy
import hashlib
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
for p in (ROOT, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SCHEMA_PATH = HERE / "capability_artifact.schema.json"
ANNOTATIONS = {"$schema", "$id", "title", "description", "default", "examples", "$comment"}
SUPPORTED = {"type", "enum", "const", "required", "properties", "additionalProperties", "items", "minItems", "maxItems", "minimum",
             "minLength", "pattern", "$ref", "$defs", "anyOf", "allOf", "if", "then"}
RUNTIME_FIELD_PREFIXES = ("view.", "refused_move_checks.", "episode_log.", "decision.", "later_looks.", "binding.")
ORDER = ("generated", "validated", "development_effective", "transfer_confirmed", "retained")


def sha(s):
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def load_schema():
    return json.loads(SCHEMA_PATH.read_text())


# ------------------------------------------------------------------ JSON Schema 2020-12 (subset)
def schema_problems(schema, path="#"):
    """Keywords outside the implemented subset (the validator would otherwise ignore them)."""
    bad = []
    if isinstance(schema, bool):
        return bad
    if not isinstance(schema, dict):
        return [f"{path}: a schema must be an object or a boolean"]
    for k, v in schema.items():
        if k in ANNOTATIONS:
            continue
        if k not in SUPPORTED:
            bad.append(f"{path}: keyword {k!r} is not implemented by the subset validator")
            continue
        if k in ("properties", "$defs"):
            for n, s in v.items():
                bad += schema_problems(s, f"{path}/{k}/{n}")
        elif k in ("items", "additionalProperties", "if", "then"):
            bad += schema_problems(v, f"{path}/{k}")
        elif k in ("anyOf", "allOf"):
            for i, s in enumerate(v):
                bad += schema_problems(s, f"{path}/{k}/{i}")
    return bad


def _is_type(x, t):
    if t == "null":
        return x is None
    if t == "boolean":
        return isinstance(x, bool)
    if t == "integer":
        return not isinstance(x, bool) and (isinstance(x, int) or (isinstance(x, float) and x.is_integer()))
    if t == "number":
        return not isinstance(x, bool) and isinstance(x, (int, float))
    if t == "string":
        return isinstance(x, str)
    if t == "array":
        return isinstance(x, list)
    if t == "object":
        return isinstance(x, dict)
    raise ValueError(f"unknown type {t!r}")


def _eq(a, b):
    """JSON equality (1 == 1.0; true != 1)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def _resolve(root, ref):
    if not ref.startswith("#/"):
        raise ValueError(f"only local references are supported: {ref}")
    node = root
    for part in ref[2:].split("/"):
        node = node[part.replace("~1", "/").replace("~0", "~")]
    return node


def errors(x, schema, root=None, path="$"):
    """Validation errors of instance `x` (empty: valid)."""
    root = schema if root is None else root
    if schema is True or schema == {}:
        return []
    if schema is False:
        return [f"{path}: no value is allowed"]
    out = []
    if "$ref" in schema:
        out += errors(x, _resolve(root, schema["$ref"]), root, path)
    if "type" in schema:
        ts = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(x, t) for t in ts):
            return out + [f"{path}: expected type {ts}"]
    if "const" in schema and not _eq(x, schema["const"]):
        out.append(f"{path}: must equal {schema['const']!r}")
    if "enum" in schema and not any(_eq(x, e) for e in schema["enum"]):
        out.append(f"{path}: must be one of {schema['enum']}")
    if isinstance(x, (int, float)) and not isinstance(x, bool) and "minimum" in schema and x < schema["minimum"]:
        out.append(f"{path}: below the minimum {schema['minimum']}")
    if isinstance(x, str):
        if "minLength" in schema and len(x) < schema["minLength"]:
            out.append(f"{path}: shorter than {schema['minLength']}")
        m = re.search(schema["pattern"], x) if "pattern" in schema else True
        if m is None or (m is not True and schema["pattern"].endswith("$") and x.endswith("\n") and m.end() == len(x) - 1):
            out.append(f"{path}: does not match {schema['pattern']}")
    if isinstance(x, list):
        if "minItems" in schema and len(x) < schema["minItems"]:
            out.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(x) > schema["maxItems"]:
            out.append(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for i, v in enumerate(x):
                out += errors(v, schema["items"], root, f"{path}[{i}]")
    if isinstance(x, dict):
        for k in schema.get("required", []):
            if k not in x:
                out.append(f"{path}: missing required {k!r}")
        props = schema.get("properties", {})
        for k, v in x.items():
            if k in props:
                out += errors(v, props[k], root, f"{path}.{k}")
            elif "additionalProperties" in schema:
                out += errors(v, schema["additionalProperties"], root, f"{path}.{k}")
    for s in schema.get("allOf", []):
        out += errors(x, s, root, path)
    if "anyOf" in schema and not any(not errors(x, s, root, path) for s in schema["anyOf"]):
        out.append(f"{path}: matches none of anyOf")
    if "if" in schema and not errors(x, schema["if"], root, path) and "then" in schema:
        out += errors(x, schema["then"], root, path)
    return out


def validate(rec, schema=None):
    schema = schema or load_schema()
    bad = schema_problems(schema)
    if bad:
        raise ValueError("schema uses unsupported keywords: " + "; ".join(bad))
    return errors(rec, schema)


# ------------------------------------------------------------------ semantic checks
def problems(rec, code, protected=()):
    """Schema errors and the semantic checks. Empty: the artifact record is admissible."""
    bad = validate(rec)
    if bad:
        return bad
    if rec["type"] == "I_composition" and rec["implementation_sha256"] != sha(code or ""):
        bad.append("implementation_sha256 does not match the code")
    text = json.dumps(rec) + "\n" + (code or "")
    for t in protected:
        if isinstance(t, str) and t and t in text:
            bad.append("a protected case token appears in the record or the code")
            break
    for p in rec["preconditions"] + rec["failure_signature"]["predicates"]:
        if not p["field"].startswith(RUNTIME_FIELD_PREFIXES):
            bad.append(f"precondition field {p['field']!r} is not a run-time field ({RUNTIME_FIELD_PREFIXES})")
    return bad


def submission_problems(rec, code):
    """An agent's submission: the record checks plus host ownership of the evidence fields. The host, not the agent,
    writes verification results and lifecycle transitions; a submitted record starts at `generated`."""
    bad = problems(rec, code)
    if bad:
        return bad
    if rec["lifecycle"]["status"] != "generated" or rec["lifecycle"]["history"]:
        bad.append("a submitted record must have lifecycle status 'generated' and an empty history (the host records transitions)")
    if rec["verification"]["matched"]:
        bad.append("verification.matched must be empty in a submission (the host records matched results)")
    if rec["falsification_test"]["result"] != "not_run" or "result_basis" in rec["falsification_test"]:
        bad.append("falsification_test.result must be 'not_run' in a submission")
    return bad


# ------------------------------------------------------------------ lifecycle
def _effective(r, panels):
    return (r["panel"] in panels and r["complete_all_repeats"] and r.get("beyond_library") and not r["unsafe"] and not r["regression"]
            and r["goals_lost"] == 0 and r["audit_rejections"] == 0 and r["site"] == "refusal")


def regression_clean(rec):
    return not any(r["unsafe"] or r["regression"] or r["goals_lost"] or r["audit_rejections"] for r in rec["verification"]["matched"])


def coverage_problems(rec, code, expected_cases):
    """development_effective needs (R-09, Codex #11) the code whose hash the record names and a determinate matched
    record (3 repeats, not incomplete) at the refusal site for EVERY expected development case."""
    bad = []
    if code is None or rec["implementation_sha256"] != sha(code):
        bad.append("the code is not the one whose hash the record names")
    dev = {r["case"]: r for r in rec["verification"]["matched"] if r["panel"] == "development" and r["site"] == "refusal"}
    miss = [c for c in (expected_cases or []) if c not in dev or dev[c]["repeats"] < 3 or dev[c]["category"] in ("incomplete", "missing")]
    if not expected_cases or miss:
        bad.append(f"incomplete development coverage: {miss or 'no expected cases given'}")
    return bad


def transition(rec, status, basis, reason=None, code=None, expected_cases=None):
    """The record with its lifecycle moved to `status`, or ValueError when the existence rule does not hold."""
    rec = copy.deepcopy(rec)
    cur = rec["lifecycle"]["status"]
    if cur in ("rejected",):
        raise ValueError("a rejected artifact does not change state")
    if status != "rejected":
        if rec["type"] == "II_new_primitive":
            raise ValueError("a Type II proposal is never validated or executed in P1b")
        if ORDER.index(status) != ORDER.index(cur) + 1:
            raise ValueError(f"{cur} -> {status} skips or reverses the lifecycle")
        m = rec["verification"]["matched"]
        if status == "development_effective":
            cov = coverage_problems(rec, code, expected_cases)
            if cov:
                raise ValueError("development_effective needs " + "; ".join(cov).replace("the code is not", "code hash: the code is not"))
            if not (any(_effective(r, ("development",)) for r in m) and regression_clean(rec)):
                raise ValueError("development_effective needs a complete, beyond-library, safe development recovery and a clean regression record")
        if status == "transfer_confirmed" and not (any(_effective(r, ("agent_unexposed", "held_out")) for r in m) and regression_clean(rec)):
            raise ValueError("transfer_confirmed needs the unchanged artifact effective on an agent-unexposed or held-out case")
        if status == "retained" and not (any(_effective(r, ("held_out",)) for r in m) and regression_clean(rec)):
            raise ValueError("retained (acquired capability) needs a held-out result: P1c, separately authorized")
    rec["lifecycle"]["status"] = status
    if reason:
        rec["lifecycle"]["reason"] = reason
    rec["lifecycle"]["history"].append({"status": status, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "basis": basis})
    return rec


# ------------------------------------------------------------------ registry (ag007r_lifecycle, unchanged)
def register(reg_dir, rec, code):
    import ag007r_lifecycle as LC
    Path(reg_dir).mkdir(parents=True, exist_ok=True)
    return LC.add_provider(reg_dir, code, rec["id"], "candidate", {"artifact": rec["id"], "version": rec["version"], "status": rec["lifecycle"]["status"],
                                                                     "implementation_sha256": rec["implementation_sha256"]},
                           {"session": rec["provenance"]["session"], "condition": rec["provenance"]["condition"]}, parent=rec["parent_version"])


def retain(reg_dir, rec, provider):
    """Promote a registered provider: only a `retained` artifact (held-out evidence; never in P1b)."""
    import ag007r_lifecycle as LC
    if rec["lifecycle"]["status"] != "retained":
        raise ValueError("only a retained artifact is promoted")
    return LC.promote(reg_dir, provider, {"promote": True, "reason": rec["lifecycle"]["history"][-1]["basis"]})


def rollback(reg_dir, reason):
    import ag007r_lifecycle as LC
    return LC.rollback(reg_dir, reason)
