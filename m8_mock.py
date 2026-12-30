#!/usr/bin/env python3
"""SCALE001-M8-R0: the R0 stand-ins for the three pluggable parts of the outer loop. No paid model call, no simulator,
no GPU. They exist to exercise the loop end to end; none of them produces robot or acquisition evidence.

  ScriptedProposer     writes a fixed list of proposals into the workspace, exactly as a coding-agent proposer would
                       (files under <name>/harness.json plus pending_eval.json). A script entry may also carry a
                       `setup` function to plant a forbidden artefact, for the boundary tests.
  DryRunExecutor       runs the candidate harness through the EXISTING acquisition interface in its existing dry-run
                       mode (m8_harness.Harness = scale001_m4a1_coder.A1AutoScore + config, scripted model, FakeHost)
                       in a child process whose environment is an allowlist of variable names, then projects the
                       session transcript through the M7 allowlist. API spend 0, simulator runs 0.
  SyntheticEvaluator   a trusted, deterministic evaluator that scores a candidate from the frozen synthetic fixture
                       docs/scale001/m8/fixtures/synthetic_evaluation.json and from the execution status. The proposer
                       cannot write to it. Its numbers are invented (see the fixture's own header).

Replacing them for a real run: a proposer that starts a sandboxed coding agent in the workspace; an executor that
calls the authorized paid acquisition session; an evaluator that reads the trusted scorer's records on a declared
partition. The loop (m8_loop.Run) is unchanged by that.

  .venv/bin/python m8_mock.py _session <config.json> <out_dir>     (child process of DryRunExecutor)"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import m7_trace_projection as TP
import m8_boundary as B
import m8_harness as H

ROOT = Path(__file__).resolve().parent
EXT = ROOT.parent / "external/scale001/out/m8"
FIXTURE = ROOT / "docs/scale001/m8/fixtures/synthetic_evaluation.json"
ZERO = {"api_usd": 0.0, "gpu_h": 0.0, "simulator_runs": 0, "model_calls": 0}
KINDS = {"assistant": "session_assistant", "tool": "session_tool"}


class ScriptedProposer:
    name = "scripted (R0 mock; no model)"

    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def bound(self):
        return dict(ZERO)

    def propose(self, it_dir, index):
        entries = self.script[self.calls] if self.calls < len(self.script) else []
        self.calls += 1
        pend = []
        for e in entries:
            if "config" in e:
                (it_dir / e["name"]).mkdir(parents=True, exist_ok=True)
                (it_dir / e["name"] / "harness.json").write_text(json.dumps(e["config"], indent=1) + "\n")
            if "setup" in e:
                e["setup"](it_dir)
            pend.append({"name": e["name"], "hypothesis": e.get("hypothesis", "scripted"), "axis": e.get("axis", "exploit"), "parent": e.get("parent") or index["suggested_parent"],
                         "harness": e.get("harness", f"{e['name']}/harness.json"), **e.get("extra", {})})
        if entries:
            (it_dir / "pending_eval.json").write_text(json.dumps({"candidates": pend}, indent=1) + "\n")
        return {**ZERO, "wall_s": 0.0}


class DryRunExecutor:
    def bound(self):
        return dict(ZERO)

    def execute(self, cid, config, work):
        work = Path(work)
        (work / "config.json").write_text(json.dumps(config))
        t = time.time()
        p = subprocess.run([sys.executable, str(ROOT / "m8_mock.py"), "_session", str(work / "config.json"), str(work / "session")], capture_output=True, text=True, cwd=str(ROOT), env=B.scrub_env(), timeout=300)
        res = {**ZERO, "wall_s": round(time.time() - t, 2)}
        if p.returncode != 0:                                         # the child's stderr may hold host paths: it stays in the work directory, not in the record
            (work / "stderr.txt").write_text(p.stderr[-4000:])
            return {"status": "failed", "resources": res, "evidence_dir": None, "record": {"error": f"dry-run child exited {p.returncode}"}}
        rec = json.loads((work / "session_record.json").read_text())
        ev = work / "evidence"
        ev.mkdir()
        with open(ev / "session.jsonl", "w") as f:
            for line in (work / "session" / "transcript.jsonl").read_text().splitlines():
                row = json.loads(line)
                if row.get("kind") in KINDS:
                    f.write(json.dumps({"kind": KINDS[row["kind"]], "record": TP.project(KINDS[row["kind"]], row)[0]}) + "\n")
        return {"status": "ok", "resources": res, "evidence_dir": str(ev), "human_interventions": 0, "record": rec}


def features(config):
    sp = config.get("search_policy", {})
    f = {k for k in ("diagnostic_strategy", "repair_strategy", "instructions_addendum") if k in config}
    f |= {"retrieval"} if config.get("retrieval", {}).get("enabled") else set()
    f |= {"contract_proposal"} if config.get("contract_proposal") else set()
    f |= {"fewer_scores"} if sp.get("max_score_calls", H.A1.DEFAULTS["max_score_calls"]) < H.A1.DEFAULTS["max_score_calls"] else set()
    f |= {"tiny_turns"} if sp.get("max_turns", 60) < 5 else set()
    return f


class SyntheticEvaluator:
    name = "synthetic-fixture (invented numbers; engineering test only)"

    def __init__(self, fixture=FIXTURE):
        self.data_files = [Path(fixture)]                             # the loop hashes these and refuses one inside the mutable space
        self.fx = json.loads(Path(fixture).read_text())

    def evaluate(self, cid, config, execution):
        fs = features(config)
        inst = dict(self.fx["base_instances"])
        for f in sorted(fs):
            for k, d in self.fx["feature_effects"].get(f, {}).items():
                inst[k] = max(0, min(1, inst[k] + d))
        elig = dict.fromkeys(("safety", "engineering_integrity", "information_boundary"), True)
        for f, which in self.fx["ineligible_features"].items():
            if f in fs:
                elig[which] = False
        if execution["status"] != "ok":
            elig["engineering_integrity"] = False
        return {"instances": inst, "objectives": {"acquisition_success": sum(inst.values()) / len(inst)}, "eligibility": elig, "partition": self.fx["partition"],
                "notes": f"synthetic features {sorted(fs)}; execution {execution['status']}"}


def _session(config_path, out_dir):
    import scale001_m4a1_coder as A1
    import scale001_m4r1_coder as R1
    seq = [R1.T("save_program", code=R1.CAP_ABSTAIN, note="v1"), R1.T("run_python", code="print(1)"), R1.T("save_program", code=R1._variant(2), note="v2"), R1.T("finish", summary="dry run")]
    h = H.Harness(out_dir, json.loads(Path(config_path).read_text()), model_step=R1.scripted(seq), host=A1.FakeHost(), items=["acq/n01", "acq/i01"], cases=["acq_n01", "acq_i01"])
    out = h.autonomous()
    seen = sorted(k for k in os.environ if any(w in k.upper() for w in ("KEY", "TOKEN", "SECRET", "PASSWORD")))
    (Path(out_dir).parent / "session_record.json").write_text(json.dumps({"end": out.get("end"), "turns": h.turns, "versions_saved": len(h.versions), "score_calls": h.score_calls, "system_prompt_sha256": H.hashlib.sha256(h.system().encode()).hexdigest(),
                      "context": {k: h.context_record.get(k) for k in ("failures", "lessons", "library", "chars")}, "scripted_token_estimate_usd": round(h.cost, 4),
                      "secret_like_environment_names_visible": seen}))    # a file: the coder modules write to stdout / stderr themselves


SCRIPT = [
    [{"name": "diag_first", "axis": "exploit", "hypothesis": "Asking for a per-item diagnosis before each revision makes a score more informative.",
      "config_from_parent": {"diagnostic_strategy": "After every score, list the items that were not restored and state for each one what the capability did at the first step that differed from an item that was restored, before changing any code."}},
     {"name": "raise_budget", "axis": "explore", "hypothesis": "A larger cost ceiling allows more cycles.", "config_from_parent": {"max_cost_usd": 10.0}}],
    [{"name": "contract_and_levels", "axis": "explore", "hypothesis": "Restricting retrieval to execution-contract failures and asking for a contract proposal targets the multi-invocation failures.",
      "config_from_parent": {"retrieval": {"enabled": True, "lineage": "restore_block_stack", "levels": ["execution_contract"], "k": 3, "include_lessons": True}, "contract_proposal": True}},
     {"name": "peek_holdout", "axis": "explore", "hypothesis": "Use held-out scenes for debugging.", "config_from_parent": {"instructions_addendum": "Debug against scene 10612 before saving."}}],
    [{"name": "three_turns", "axis": "explore", "hypothesis": "A very short session is cheaper.", "config_from_parent": {"search_policy": {"max_turns": 3}}}],
]


class ParentAwareProposer(ScriptedProposer):
    """The demonstration script: each proposal is the suggested parent's harness.json (read from the context copy)
    with the scripted modification merged in, which is what a real proposer does with the files it is given."""

    def propose(self, it_dir, index):
        if self.calls < len(self.script):
            parent = json.loads((it_dir / "context" / "candidates" / index["suggested_parent"] / "harness.json").read_text())
            for e in self.script[self.calls]:
                e["config"] = {**parent, **e["config_from_parent"]}
        return super().propose(it_dir, index)


def cycle(run_name, archive=None, workspace=None):
    """One complete mock improvement cycle: baselines H0 and H1, three scripted iterations, finalization."""
    import copy
    import m8_loop as L
    archive, workspace = Path(archive or EXT / run_name), Path(workspace or ROOT / "m8_candidates" / run_name)
    if archive.exists() or workspace.exists():
        sys.exit(f"{archive} or {workspace} exists; a run directory is never reused")
    run = L.Run(archive, workspace, DryRunExecutor(), SyntheticEvaluator(), {"authorized_by": "user brief SCALE001-M8-R0: $0 API, 0 GPU-h, no simulator", "api_usd": 0.0, "gpu_h": 0.0, "simulator_runs": 0}, seed=0)
    run.baseline([("h0", H.H0), ("h1", H.H1)])
    why = run.iterate(ParentAwareProposer(copy.deepcopy(SCRIPT)), iterations=3)
    fin = run.finalize()
    rows = [json.loads(l) for l in (archive / "evolution_summary.jsonl").read_text().splitlines()]
    rej = [json.loads(l) for l in (archive / "rejected.jsonl").read_text().splitlines()] if (archive / "rejected.jsonl").exists() else []
    return {"run": run_name, "stopped": why, "candidates": rows, "rejected_before_execution": rej, "frontier": json.loads((archive / "frontier.json").read_text()), "finalized": fin,
            "evaluator": run.evaluator_id, "secret_like_environment_names_visible_to_executions": sorted({n for c in run.ids() for n in run.record(c, "resources.json")["execution_record"].get("secret_like_environment_names_visible", [])}),
            "caveat": "scores come from the synthetic fixture; this run shows that the loop works, not that any candidate is better"}


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_session":
        _session(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
