#!/usr/bin/env python3
"""SCALE001-M7-R1: immutable H0 baseline manifest of the acquisition methodology as it stood BEFORE any M7 addition
(no model call, no simulator, no GPU; reads files and imports the harness modules only).

H0 = the M4-A1 acquisition harness (scale001_m4a1_coder.py over the M4-R1 and M3 harnesses) with its prompt templates,
tools, automatic scoring, selection rule, guards, model configuration and the evaluation interfaces it scores through.
The manifest records sha256 of every such file (hand-listed by role, plus the static import closure of the harness),
of the constructed prompt templates and tool schemas, and of the as-run records of the one paid H0 session.

  .venv/bin/python m7_h0_manifest.py freeze    write docs/scale001/m7/h0_baseline_manifest.json ONCE (refuses to overwrite)
  .venv/bin/python m7_h0_manifest.py verify    recompute and list every difference from the frozen manifest

Nothing in H0 imports an m7_* module (tested), so H0 can be reproduced from this manifest independently of M7."""
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXT = ROOT.parent / "external/scale001"
OUT = ROOT / "docs/scale001/m7/h0_baseline_manifest.json"
ENTRY = "scale001_m4a1_coder.py"
S = "docs/scale001/m4a1/session/"

ROLES = {
    "acquisition_harness": ["scale001_m4a1_coder.py", "scale001_m4r1_coder.py", "scale001_m3_coder.py", "ag001_coder.py", "src/robot_agent/coding_agent.py"],
    "prompt_construction": ["scale001_m4r1_coder.py", "scale001_m4a1_coder.py", "docs/scale001/m4r1/capability_contract.md", "docs/scale001/m4r1/acquisition_experience.md"],
    "available_tools": ["scale001_m4r1_toolhost.py", "scale001_m3_toolhost.py", "docs/scale001/m4r1/tool_inventory.json"],
    "candidate_scoring": ["acquisition_autoscore.py", "scale001_m4r1_scorer.py", "scale001_m4r1_scenes.py", "scale001_m4r1_items.py", "docs/scale001/m4r1/acquisition_items.json",
                          "docs/scale001/m4r1/evaluation_protocol.json"],
    "candidate_selection": ["scale001_m4a1_coder.py", "acquisition_autoscore.py"],
    "registry_retrieval": ["ag007r_lifecycle.py", "src/robot_agent/research_memory.py"],
    "dependency_handling": ["ag_capability_deps.py", "ag_lineage_park.py"],
    "resource_guards": ["campaign_budget.py", "scale001_m4_simguard.py", "scale001_m4r1_toolhost.py", "docs/scale001/m4a1/budget.json", "docs/scale001/m4a1/paid_authorization.json",
                        "docs/scale001/m4a1/protocol_amendment_1.json"],
    "evaluation_interfaces": ["scale001_m3_runtime.py", "scale001_m3_cap_child.py", "scale001_m3_sidecar.py", "scale001_m3_kin.py", "src/robot_agent/code_sandbox.py", "src/robot_agent/sandbox_child.py",
                              "scale001_eval_recorder_m3.py", "scale001_eval_recorder_m4.py", "scale001_eval_recorder_m4rc.py", "scale001_m4rc_provenance.py",
                              "docs/scale001/m4rc/comparison_protocol_v2_final.json", "docs/scale001/m4rc/run_m4rc.sh"],
    "as_run_records": [S + f for f in ("synthesis.json", "selection.json", "transcript.jsonl", "autoscore.jsonl", "api_ledger.json", "programs/v1.py", "programs/v2.py", "programs/v3.py",
                                       "selected/restore_block_stack_v3_1efe54cf8c5d.py")] + ["docs/scale001/m4a1/acquisition_result.json", "docs/scale001/m4a1/freeze_verification.json"],
}
EXTERNAL = {"launcher_run_m4r1": EXT / "run_m4r1.sh", "launcher_run_m3": EXT / "run_m3.sh", "launcher_run_m4rc": EXT / "run_m4rc.sh"}
NOTES = {
    "registry_retrieval": "H0 gave the coding agent NO registry, library or cross-session experience retrieval (docs/scale001/m7r0/historical_experience_audit.md section 3.15); "
                          "the two files are the registry mechanisms that existed, hashed so that later wiring is detectable",
    "dependency_handling": "existing mechanisms; not invoked by the M4-A1 session (restore_block_stack/1 declared no dependency)",
    "prompt_construction": "system prompt = scale001_m4r1_coder.TASK with bounds/limits substituted (Synthesis.system) + scale001_m4a1_coder.CYCLE; the bounds come from the tool host, "
                           "so the exact as-run prompt text was not stored in the session records: template hashes are recorded, the as-run text is UNAVAILABLE",
    "candidate_selection": "scale001_m4a1_coder.select: scored in session, eligible, no harness error, minimum selection_D, earlier version on ties; no model request",
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tsha(obj):
    return hashlib.sha256((obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True)).encode()).hexdigest()


def closure(entry=ENTRY):
    """Repository files reachable from the harness entry point by static imports (root modules and src/robot_agent)."""
    seen, todo = set(), [ROOT / entry]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for n in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else ([n.module] + [f"{n.module}.{a.name}" for a in n.names]) if isinstance(n, ast.ImportFrom) and n.module else []
            for name in names:
                for base in (ROOT, ROOT / "src"):
                    c = base / (name.replace(".", "/") + ".py")
                    if c.exists():
                        todo.append(c)
    return sorted(str(f.relative_to(ROOT)) for f in seen)


def constructed():
    """Hashes of what the harness modules construct at import time (no session, no host, no request)."""
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    import scale001_m3_coder as M3
    import scale001_m4a1_coder as A1
    import scale001_m4r1_coder as R1
    from robot_agent.coding_agent import PRICES
    syn = json.loads((ROOT / S / "synthesis.json").read_text())
    auto = [json.loads(x) for x in (ROOT / S / "autoscore.jsonl").read_text().splitlines()]
    return {"prompt_templates_sha256": {"scale001_m4r1_coder.TASK": tsha(R1.TASK), "scale001_m4a1_coder.CYCLE": tsha(A1.CYCLE)},
            "tools": {"names": [t["name"] for t in A1.TOOLS], "schemas_sha256": tsha(A1.TOOLS)},
            "sandbox_allowed_imports": list(M3.ALLOWED),
            "model_configuration": {"defaults": A1.DEFAULTS, "defaults_sha256": tsha(A1.DEFAULTS), "price_table_per_mtok": PRICES[A1.DEFAULTS["model"]],
                                    "as_run_limits": syn["limits"],
                                    "as_run_limits_differing_from_defaults": sorted(k for k in set(syn["limits"]) | set(A1.DEFAULTS) if syn["limits"].get(k) != A1.DEFAULTS.get(k)),
                                    "as_run_model": syn["model"], "as_run_effort": syn["effort"]},
            "scoring": {"condition": R1.COND, "eval_files": [str(p.relative_to(ROOT)) for p in R1.EVAL_FILES], "as_run_eval_hash": auto[0]["eval_hash"],
                        "as_run_selection_rule": auto[0]["selection_rule"]},
            "guards": {"session_usd": A1.SESSION_USD, "min_balance_usd": A1.MIN_BALANCE_USD, "disk_margin_gb": A1.DISK_MARGIN_GB, "stops": list(A1.STOPS)}}


def build():
    roles = {r: {f: sha(ROOT / f) for f in fs} for r, fs in ROLES.items()}
    cl = closure()
    return {"id": "SCALE001-M7-R1 H0 acquisition baseline manifest", "interface_version": "h0/1",
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
            "what": "the acquisition methodology before M7: every file by role with sha256, the static import closure of the harness entry point, constructed prompt/tool/config hashes "
                    "and the as-run records of the one paid H0 session (M4-A1). No acquisition was run to produce this manifest.",
            "roles": roles, "notes": NOTES,
            "import_closure": {"entry": ENTRY, "files": {f: sha(ROOT / f) for f in cl}},
            "external_files": {k: {"path": str(p), "sha256": sha(p)} for k, p in EXTERNAL.items()},
            "constructed": constructed(),
            "unavailable": {"as_run_system_prompt_text": "not stored by the session (see notes.prompt_construction)",
                            "container_image_digest": "not recorded in the repository records read for this manifest",
                            "billed_api_cost": "only an estimate from token usage exists (synthesis.json cost_is)"},
            "m7_independence": "no file in roles or import_closure imports a module named m7_* (tests/test_scale001_m7.py)"}


def diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in diff(a.get(k), b.get(k), f"{path}/{k}")]
    return [] if a == b else [path]


def verify():
    frozen = json.loads(OUT.read_text())
    now = build()
    return [d for d in diff(frozen, now) if d != "/git_head"]


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        if OUT.exists():
            sys.exit(f"{OUT} exists; the H0 manifest is written once")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(build(), indent=1, sort_keys=True) + "\n")
        OUT.with_suffix(".sha256").write_text(sha(OUT) + "\n")
        print(sha(OUT))
    elif sys.argv[1:] == ["verify"]:
        d = verify()
        print(json.dumps({"differences": d, "manifest_sha256_ok": sha(OUT) == OUT.with_suffix(".sha256").read_text().strip()}))
        sys.exit(1 if d else 0)
    else:
        sys.exit(__doc__)
