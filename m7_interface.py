#!/usr/bin/env python3
"""SCALE001-M7-R1: the minimal versioned interface a later M8 methodology-optimization loop can build on (pure Python;
no model call, no simulator; NO outer loop is implemented here).

What it exposes, and the published method each piece is for:
  Archive            append-only candidate archive on disk: source files, hashes, parent, projected traces, objectives.
                     Meta-Harness gives its proposer a filesystem of every prior candidate's code, scores and raw
                     traces; this is that filesystem's contract, with traces restricted to privilege-safe projections.
  pareto_front       non-dominated candidates over named objectives (quality, API $, GPU-h, human interventions)
  instance_front     candidates that are best on at least one evaluation instance: the pool GEPA's Pareto candidate
                     selector samples parents from. Written here from the paper's description; the gepa package is not
                     installed and none of its code is used.
  experience         lineage / capability / signature retrieval of concrete failures with the lessons they support
  library            purpose-scoped capability retrieval
  evaluation_request a DATA record asking for an independent evaluation. Nothing here runs an evaluation or writes a
                     verdict: evaluation, scoring, gates, protocols and partitions stay outside the mutable search space.

IMMUTABLE lists what no proposer may ever edit. H0 (docs/scale001/m7/h0_baseline_manifest.json) is immutable too: a
candidate harness is always a NEW file set registered in the archive, never an edit of an H0 file."""
import fnmatch
import hashlib
import json
import re
from pathlib import Path

import m7_experience as EXP
import m7_library_access as ACC
import m7_trace_projection as TP

INTERFACE_VERSION = "m7-m8/1"
ROOT = Path(__file__).resolve().parent
H0 = ROOT / "docs/scale001/m7/h0_baseline_manifest.json"
IMMUTABLE = ("scale001_eval_recorder*.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "scale001_m3_sidecar.py", "scale001_m4r1_scorer.py", "scale001_m4r1_scenes.py",
             "scale001_m4r1_toolhost.py", "scale001_m3_toolhost.py", "scale001_m4_simguard.py", "scale001_m4rc_provenance.py", "scale001_*_analyze.py", "acquisition_autoscore.py", "campaign_budget.py",
             "ag007r_lifecycle.py", "ag_capability_deps.py", "ag_lineage_park.py", "src/robot_agent/code_sandbox.py", "src/robot_agent/sandbox_child.py", "m7_*.py", "tests/*",
             "docs/scale001/m4rc/*", "docs/scale001/m4r1/*", "docs/scale001/m4a1/*", "docs/scale001/m4v1/*", "docs/scale001/m7/*", "*lifecycle.json", "*index.json")
MUTABLE_TARGETS = {"feedback_projection": "which projected trace fields and how many items a coder sees", "prompt_and_tool_descriptions": "system prompt text and tool descriptions of a NEW harness file",
                   "cycle_rules": "when to save / check / score, repair limits", "retrieval_policy": "what a coder reads from the library and the failure memory before coding"}
OBJECTIVE_SENSE = ("max", "min")
CANDIDATE_DIR = "m8_candidates"          # the only place a proposer may write (does not exist yet; created in M8)
ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def admit_trace(path):
    """A file enters an archive only if every line is a {"kind", "record"} envelope that the allowlist projection
    maps onto itself with nothing dropped (so it IS a projection), and its path passes the source guard."""
    TP.guard_path(path)
    for line in Path(path).read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise TP.ProjectionError(f"{Path(path).name}: not line-delimited JSON") from None
        if not (isinstance(row, dict) and set(row) == {"kind", "record"}) or TP.project(row["kind"], row["record"]) != (row["record"], []):
            raise TP.ProjectionError(f"{Path(path).name}: not a projected trace row")


def h0():
    return json.loads(H0.read_text())


def is_mutable(path):
    """DEFAULT DENY: only a file inside the one candidate directory (CANDIDATE_DIR) is mutable. IMMUTABLE and the H0
    file list are checked as well, so a later widening of the candidate directory cannot expose them."""
    try:
        rel = str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return False
    m = h0()
    frozen = set(m["import_closure"]["files"]) | {f for r in m["roles"].values() for f in r}
    return rel.startswith(CANDIDATE_DIR + "/") and rel not in frozen and not any(fnmatch.fnmatch(rel, pat) for pat in IMMUTABLE)


class Archive:
    """<dir>/<candidate_id>/{entry.json, source/..., traces/...}. Entries are written once."""

    def __init__(self, directory):
        self.dir = Path(directory)

    def add(self, candidate_id, parent, source_files, harness_config, traces_dir=None, objectives=None):
        if not isinstance(candidate_id, str) or not ID.match(candidate_id) or ".." in candidate_id:
            raise ValueError(f"candidate id {candidate_id!r}")
        d = self.dir / candidate_id
        if d.exists():
            raise FileExistsError(f"{candidate_id}: archive entries are never overwritten")
        if parent is not None and parent != "H0" and not (self.dir / parent).exists():
            raise ValueError(f"unknown parent {parent}")
        traces = sorted(f for f in Path(traces_dir).rglob("*") if f.is_file()) if traces_dir is not None else []
        for f in traces:                                                    # checked before anything is written
            admit_trace(f)
        (d / "source").mkdir(parents=True)
        files = {}
        for name, text in sorted(source_files.items()):
            (d / "source" / Path(name).name).write_text(text)
            files[Path(name).name] = hashlib.sha256(text.encode()).hexdigest()
        for f in traces:
            (d / "traces" / f.relative_to(traces_dir)).parent.mkdir(parents=True, exist_ok=True)
            (d / "traces" / f.relative_to(traces_dir)).write_bytes(f.read_bytes())
        entry = {"interface": INTERFACE_VERSION, "id": candidate_id, "parent": parent, "source_sha256": files, "harness_config_sha256": hashlib.sha256(json.dumps(harness_config, sort_keys=True).encode()).hexdigest(),
                 "harness_config": harness_config, "objectives": objectives or {}, "evaluation": "none: verdicts are written only by a human-run trusted script"}
        (d / "entry.json").write_text(json.dumps(entry, indent=1, sort_keys=True) + "\n")
        return entry

    def list(self):
        return [json.loads(p.read_text()) for p in sorted(self.dir.glob("*/entry.json"))]

    def source(self, candidate_id):
        return {p.name: p.read_text() for p in sorted((self.dir / candidate_id / "source").iterdir())}

    def traces(self, candidate_id):
        return sorted(str(p.relative_to(self.dir / candidate_id)) for p in (self.dir / candidate_id / "traces").rglob("*") if p.is_file())


def pareto_front(entries, objectives):
    """Ids of non-dominated entries. objectives: {name: "max" | "min"}. Entries missing an objective are not compared
    (returned under "incomplete"), never silently treated as zero."""
    if not objectives or any(s not in OBJECTIVE_SENSE for s in objectives.values()):
        raise ValueError("objectives: {name: 'max' | 'min'}")
    full = [e for e in entries if all(isinstance(e["objectives"].get(k), (int, float)) for k in objectives)]
    val = lambda e: [e["objectives"][k] if s == "max" else -e["objectives"][k] for k, s in objectives.items()]  # noqa: E731
    dom = lambda a, b: all(x >= y for x, y in zip(val(a), val(b))) and val(a) != val(b)  # noqa: E731
    return {"front": sorted(e["id"] for e in full if not any(dom(o, e) for o in full)), "incomplete": sorted(e["id"] for e in entries if e not in full)}


def instance_front(scores):
    """scores: {candidate: {instance: score}} (higher is better). Candidates that reach the best score on at least one
    instance, with the instances they win or tie (GEPA's per-instance Pareto pool, as described in the paper)."""
    inst = sorted({i for s in scores.values() for i in s})
    best = {i: max(s[i] for s in scores.values() if i in s) for i in inst}
    return {c: w for c, w in ((c, [i for i in inst if s.get(i) == best[i]]) for c, s in sorted(scores.items())) if w}


def experience(lineage=None, capability=None, signature=None, k=5):
    mem = EXP.Memory()
    fails = mem.failures(lineage=lineage, capability=capability, signature=signature, k=k)
    return {"interface": INTERFACE_VERSION, "failures": fails, "lessons": mem.lessons_for(fails), "text": EXP.render(fails)}


def library(log=None):
    return ACC.Library(log=log)


def evaluation_request(candidate_id, protocol_path, partition_label):
    """A request record only. The protocol must be an existing frozen file; its hash is fixed in the request."""
    p = ROOT / protocol_path
    return {"interface": INTERFACE_VERSION, "candidate": candidate_id, "protocol": protocol_path, "protocol_sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "partition": partition_label,
            "status": "requested", "run_by": "a human-authorized trusted driver outside this interface", "verdict": None}
