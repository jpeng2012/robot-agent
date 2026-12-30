#!/usr/bin/env python3
"""SCALE001-M7-R1: privilege-safe, acquisition-facing projection of trusted traces (pure Python; no model call, no
simulator). The trusted originals are only read, never changed, moved or removed.

Why: a Meta-Harness-style proposer and the ASPIRE trace engine both work from raw execution traces, not summaries.
Our raw records mix what a coding agent may legitimately see with what it must never see (offline oracle labels,
success flags of downstream evaluation, object poses, replaced-seed bookkeeping). The projection is therefore an
EXPLICIT ALLOWLIST WITH TYPES per record kind (SCHEMAS): a key that is not listed is dropped and counted, a listed key
with the wrong type stops the projection (fail closed). Text-pattern checks exist only as a second line of defence
(secret-looking strings; an independent key scan in assert_clean). No code of Meta-Harness or ASPIRE is used.

Record kinds and where their content was available at run time:
  session_assistant / session_tool   coding-session transcript rows: the agent's own requests and the tool results it received
  autoscore_event                    harness score journal (no labels)
  acquisition_score                  exactly the score fields the M4-A1 agent received (criteria, selection_D, per-item
                                     outcome / end / steps / evidence): authorized evaluator feedback of the ACQUISITION
                                     partition. The stored per_item rows with oracle labels are not in the schema.
  episode_summary                    downstream episode: plan, runtime triggers and interventions with action provenance,
                                     provider decisions, gripper events. No oracle status, no oracle values, no replaced-seed
                                     list, no explicit success flag. THE OUTCOME IS NOT HIDDEN: the environment stops on
                                     success, so `steps` < the episode limit is equivalent to official success, and
                                     `predictions`, invocation end / end_step, the last event steps and limit refusals carry
                                     the same information. These projections remove ORACLE and privileged-state content
                                     only; they exist for CONSUMED development pools and must never be given to a coder
                                     whose candidates are later evaluated on the same scenes.
  episode_step                       executed action, commanded state and its source (policy / capability)
  runtime_row                        the frozen runtime observation record (joint, gripper, TCP, camera calibration)

Refused outright (guard): any path under a `privileged` directory or named priv_*, any record or path of a protected
partition (scene seeds 10600-10659 and 10900-10999; Contact-4 seeds 0-9), any file that is not .json / .jsonl.

  .venv/bin/python m7_trace_projection.py apply <out_dir>   project the permitted M4-A1, M4-V1 and RC-V1 records"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXT = ROOT.parent / "external/scale001/out/m4r1"
VERSION = "m7-trace-projection/1"
PROTECTED_SEEDS = (range(10600, 10660), range(10900, 11000))
RUNTIME_ARMS = ("A", "F", "R")          # in recorder arms B and E `acted` is the offline oracle's verdict (scale001_eval_recorder_m4rc.py)
SEEDLESS = ("episode_step", "runtime_row")   # no seed inside the row: the source path must name one
NUM, INT, STR, BOOL, NULL = "num", "int", "str", "bool", "null"
VEC = [(NUM,)]
SECRET = re.compile(r"sk-ant-|hf_[A-Za-z0-9]{20,}|api[_-]?key\s*[=:]|BEGIN [A-Z ]*PRIVATE KEY|/proc/\d+/environ", re.I)
DENY_KEYS = re.compile(r"oracle|privileged|is_success|success_signal|reward|b[23]_on_b[12]|moved_m|construct_valid|entit(y_|ies)|evaluator_seed|object_pose|block_pose|actor_pose|^success$|^solved$", re.I)

_DECISION = {"step": (INT,), "status": (STR,), "evidence": (STR, NULL), "n_actions": (INT, NULL), "compute_s": (NUM, NULL), "wall_s": (NUM, NULL)}
_POSE = {"left": VEC, "right": VEC}
SCHEMAS = {
    "session_assistant": {"t": (NUM,), "kind": (STR,), "turn": (INT,), "stop_reason": (STR, NULL), "cost_usd": (NUM,), "bound_usd": (NUM,), "text": [(STR,)],
                          "usage": {"input_tokens": (INT,), "output_tokens": (INT,), "cache_read_input_tokens": (INT,), "cache_creation_input_tokens": (INT,)},
                          "tool_calls": [{"name": (STR,), "input": {"code": (STR,), "note": (STR,), "case": (STR,), "version": (INT,)}}]},
    "session_tool": {"t": (NUM,), "kind": (STR,), "name": (STR,), "seconds": (NUM,), "is_error": (BOOL,), "result": (STR,)},
    "autoscore_event": {"event": (STR,), "turn": (INT,), "score_calls": (INT,), "t": (NUM,), "eval_hash": (STR,), "max_saves": (INT,), "max_score_calls": (INT,), "selection_rule": (STR,),
                        "condition": (STR,), "version": (INT,), "sha256": (STR,), "score_call": (INT,), "detail": (STR,), "end": (STR,)},
    "acquisition_score": {"criteria": {"*": {"value": (NUM,), "n": (INT,)}}, "selection_D": (NUM,), "eligible": (BOOL,), "harness_error": (STR, NULL),
                          "outcomes": {"counts": {"*": (INT,)}, "items": {"*": {"outcome": (STR,), "end": (STR,), "steps_used": (INT,), "blocks_lifted": (INT,), "evidence": (STR, NULL)}}}},
    "episode_summary": {"episode": (INT,), "seed": (INT,), "steps": (INT,), "wall_s": (NUM,), "instruction": (STR,), "recorder": (STR,), "predictions": (INT,), "first_chunk_sha256": (STR, NULL),
                        "plan": {"env_seed": (INT,), "policy_seed": (INT,), "rollout": (INT,), "arm": (STR,), "capability": (STR, NULL), "ownership": (STR, NULL), "derive_if_no_trigger": (BOOL,)},
                        "interventions": [{"step": (INT,), "arm": (STR,), "release_step": (INT, NULL), "release_index": (INT, NULL), "instruction": (STR,), "kind": (STR,), "ownership": (STR, NULL)}],
                        "grip_events": [{"step": (INT,), "arm": (STR,), "to": (STR,)}],
                        "trigger_candidates": [{"release_step": (INT,), "release_index": (INT,), "trigger_step": (INT,), "release_source": (STR,), "acted": (BOOL,), "not_acted_because": (STR, NULL)}],
                        "capability": {"steps_under_capability": (INT,),
                                       "invocations": [{"release_step": (INT, NULL), "trigger_step": (INT, NULL), "release_index": (INT, NULL), "invocation": (INT,), "start_step": (INT,), "end": (STR,),
                                                        "detail": (STR, NULL), "end_step": (INT, NULL), "steps": (INT,), "wall_s": (NUM,), "calls": (INT,), "compute_s": (NUM,), "provenance": (STR,), "continuation": (INT, BOOL, NULL),
                                                        "decisions": [_DECISION]}]}},
    "episode_step": {"step": (INT,), "t": (NUM,), "source": (STR,), "action": VEC, "state": VEC},
    "runtime_row": {"step": (INT,), "qpos_measured": VEC, "gripper_cmd": VEC, "finger_m": VEC, "gripper_measured": VEC, "tcp_pose": _POSE, "endlink_pose": _POSE,
                    "cameras": {"*": {"K": [VEC], "E": [VEC], "cam2world_gl": [VEC]}}},
}


class ProjectionError(Exception):
    pass


def guard_path(path):
    """Refuse sources that must never be projected, whatever their content. The path is resolved first (symlinks,
    relative paths), compared case-insensitively, and EVERY number in it is checked against the protected ranges, so a
    seed written without the word 'seed' is refused too. Anything of the Contact-4 benchmark is refused entirely.
    Returns the seeds named 'seed<N>' in the resolved path."""
    p = Path(path).resolve()
    low = str(p).lower()
    if p.suffix.lower() not in (".json", ".jsonl"):
        raise ProjectionError(f"not a json record: {p.name}")
    if "priv" in low.replace("private", ""):
        raise ProjectionError(f"privileged source refused: {p}")
    if "contact" in low:
        raise ProjectionError(f"Contact-4 material is never projected: {p}")
    for m in re.finditer(r"\d+", low):
        guard_seed(int(m.group(0)))
    return [int(m.group(1)) for m in re.finditer(r"seed[-_=]?(\d+)", low)]


def guard_seed(seed):
    if any(seed in r for r in PROTECTED_SEEDS):
        raise ProjectionError(f"protected partition seed {seed} refused")


def _leaf(v, types, path):
    if v is None:
        ok = NULL in types
    elif isinstance(v, bool):
        ok = BOOL in types
    elif isinstance(v, int):
        ok = INT in types or NUM in types
    elif isinstance(v, float):
        ok = NUM in types
    else:
        ok = isinstance(v, str) and STR in types
        if ok and SECRET.search(v):
            raise ProjectionError(f"{path}: secret-looking text")
    if not ok:
        raise ProjectionError(f"{path}: {type(v).__name__} not allowed here (expected {types})")
    return v


def _walk(obj, schema, path, dropped):
    if isinstance(schema, tuple):
        return _leaf(obj, schema, path)
    if isinstance(schema, list):
        if not isinstance(obj, list):
            raise ProjectionError(f"{path}: expected a list")
        return [_walk(x, schema[0], f"{path}/[]", dropped) for x in obj]
    if not isinstance(obj, dict):
        raise ProjectionError(f"{path}: expected an object")
    out = {}
    for k, v in obj.items():
        s = schema.get(k, schema.get("*"))
        if s is None:
            dropped.append(f"{path}/{k}")
        else:
            out[k] = _walk(v, s, f"{path}/{k}", dropped)
    return out


def project(kind, record):
    """(projected record, list of dropped key paths). Unknown kind, wrong type or secret-looking text raise."""
    if kind not in SCHEMAS:
        raise ProjectionError(f"no schema for {kind!r}")
    if not isinstance(record, dict):
        raise ProjectionError("a record is an object")
    plan = record.get("plan") if isinstance(record.get("plan"), dict) else {}
    for s in (record.get("seed"), record.get("env_seed"), plan.get("seed"), plan.get("env_seed")):   # every place a seed is carried
        if isinstance(s, int) and not isinstance(s, bool):
            guard_seed(s)
    if kind == "episode_summary" and plan.get("arm") not in RUNTIME_ARMS:
        raise ProjectionError(f"recorder arm {plan.get('arm')!r} refused: its 'acted' field is decided by the offline oracle")
    dropped = []
    out = _walk(record, SCHEMAS[kind], "", dropped)
    if kind == "episode_summary" and out.get("plan", {}).get("capability"):
        out["plan"]["capability"] = Path(out["plan"]["capability"]).name          # the file name carries the content hash; host paths are not needed
    assert_clean(out)
    return out, dropped


def assert_clean(obj, path=""):
    """Independent second check on a projected object: no key name of a known privileged kind may be present."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if DENY_KEYS.search(k):
                raise ProjectionError(f"privileged key in projection: {path}/{k}")
            assert_clean(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for v in obj:
            assert_clean(v, path)


def project_file(kind, src, dst=None, kind_of=None):
    """Project a .json or .jsonl file. kind_of(row) may choose the kind per row (None = skip the row, counted)."""
    seeds = guard_path(src)
    src = Path(src)
    if kind in SEEDLESS and not seeds:
        raise ProjectionError(f"{kind} rows carry no seed; the source path must name one (seed<N>): {src}")
    rows = [json.loads(x) for x in src.read_text().splitlines() if x.strip()] if src.suffix == ".jsonl" else [json.loads(src.read_text())]
    out, dropped, skipped = [], set(), 0
    for r in rows:
        k = kind_of(r) if kind_of else kind
        if k is None:
            skipped += 1
            continue
        o, d = project(k, r)
        out.append({"kind": k, "record": o})
        dropped.update(re.sub(r"/acq/[a-z]\d+", "/*", x) for x in d)
    text = "".join(json.dumps(o, sort_keys=True) + "\n" for o in out)
    if dst:
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_text(text)
    return {"source": str(src), "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "rows": len(out), "skipped_rows": skipped, "dropped_keys": sorted(dropped),
            "projection_sha256": hashlib.sha256(text.encode()).hexdigest()}


def apply(out_dir):
    """Project the permitted consumed records: the M4-A1 session (tracked copy), and the episode summaries of M4-V1
    (10350-10379) and RC-V1 (10800-10859). Step and runtime rows are supported by the schemas but not materialised here."""
    out, man = Path(out_dir), []
    S = ROOT / "docs/scale001/m4a1/session"
    man.append(project_file(None, S / "transcript.jsonl", out / "m4a1/transcript.jsonl", kind_of=lambda r: {"assistant": "session_assistant", "tool": "session_tool"}.get(r.get("kind"))))
    man.append(project_file("autoscore_event", S / "autoscore.jsonl", out / "m4a1/autoscore.jsonl"))
    for f in sorted((S / "scores").glob("a1_score*_v[0-9].json")):
        man.append(project_file("acquisition_score", f, out / "m4a1/scores" / f.name))
    for stage, pat in (("m4v1", "v1_b0*/record/*/summary.json"), ("rcv1", "rcv1_p[0-9][0-9]/record/*/summary.json")):
        for f in sorted(EXT.glob(pat)):
            man.append(project_file("episode_summary", f, out / stage / f.parts[-4] / f"{f.parts[-2]}.json"))
    for m in man:
        m["source"] = str(Path(m["source"]).relative_to(ROOT.parent))
    res = {"schema": VERSION, "n_files": len(man), "n_rows": sum(m["rows"] for m in man), "dropped_key_paths_all": sorted({d for m in man for d in m["dropped_keys"]}), "files": man}
    (out / "manifest.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return res


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "apply":
        r = apply(sys.argv[2])
        print(json.dumps({k: v for k, v in r.items() if k != "files"}, indent=1))
    else:
        sys.exit(__doc__)
