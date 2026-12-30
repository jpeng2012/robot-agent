#!/usr/bin/env python3
"""SCALE001-M8-R0: the minimal outer loop over acquisition-harness candidates (pure Python; no model call, no
simulator in this file; what a step costs is decided by the proposer / executor / evaluator objects passed in).

ADAPTED FROM Meta-Harness, stanford-iris-lab/meta-harness @ 430235011563837090d9c608f8ab4a72dc053de4 (MIT),
reference_examples/text_classification/meta_harness.py. The control flow of its run_evolve is kept; no line of it is
copied. Mapping (theirs -> here):
  Phase 0 baselines                              -> Run.baseline (H0, H1), evaluated like any candidate
  render_task_prompt + run directories           -> Run.context: a directory of prior candidate source, results and
                                                    execution evidence the proposer may read (a filesystem, not a summary)
  propose_claude -> pending_eval.json            -> proposer.propose(workspace, context) -> pending_eval.json
                                                    {"candidates": [{"name", "hypothesis", "axis", "parent", "harness"}]}
  validate_candidates (import check, 30 s)       -> Run.admit: canonical path, file set, schema allowlist, text scan
  run_benchmark --memory <name>                  -> executor.execute, then evaluator.evaluate (two separate objects)
  frontier_val.json / evolution_summary.jsonl    -> frontier.json / evolution_summary.jsonl, one row per candidate
  finalize_run (test once; then no more search)  -> Run.finalize: writes a REQUEST for the trusted confirmatory
                                                    evaluation and closes the run; it evaluates nothing itself
DIFFERENCES, on purpose:
  parent selection   Meta-Harness has none (the proposer reads everything). Here a parent is drawn with GEPA's Pareto
                     sampler (m8_gepa_select) and offered to the proposer, which may name any archived eligible parent.
  candidates         JSON configuration inside a fixed editable surface (m8_harness), not arbitrary code.
  evidence           only allowlist-projected traces enter the archive or the proposer's context (m7 projection).
  hard requirements  safety, engineering integrity and information boundary gate eligibility; they are not objectives.
  budget             a human-authorized ceiling passed to Run; a step whose bound would exceed it does not start.

TRUST BOUNDARY. The proposer writes only inside `workspace`. The archive, the evaluator, this file and everything else
are outside it. A verdict exists only as the return value of the trusted evaluator: there is no call that accepts a
score from a proposer or from a person. The loop itself enforces what does not depend on the evaluator: a failed or
faulted execution, non-finite numbers, a changed instance set or partition, and unclean evidence each make a
candidate ineligible.

M8-R1 additions (this file keeps the R0 control flow):
  meter       when a m8_meter.Meter is passed, what a step cost is read from the meter (reservations settled from API
              responses and the trusted tool host), never from what a proposer or executor reports about itself; the
              evaluator's own use is metered and budgeted too.
  seals       every archived candidate is sealed: the sha256 of every file of its entry (source, diff, traces,
              evaluation, resources), of the ledger entries so far, of the summary and of the previous seal go into the
              append-only integrity.jsonl. verify() recomputes all of it; select, context and finalize refuse an
              archive that does not verify. A seal makes later edits EVIDENT; it does not prevent them.
  frontier    reconstruct_frontier() rebuilds the selection frontier from the sealed evaluations alone and compares it
              with the stored frontier.json.
  backend     the acquisition environment (m8_harness.backend); "stack" by default.
In R0 the proposer is a trusted scripted object in the same process; a real coding-agent proposer runs through
m8_sandbox (bwrap: read-only context, one writable workspace, no network, no credentials).

  .venv/bin/python m8_loop.py mock <run_name>    the complete R0 cycle with the scripted stand-ins of m8_mock.py"""
import difflib
import hashlib
import inspect
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

import m7_interface as I
import m8_boundary as B
import m8_gepa_select as G
import m8_harness as H

VERSION = "m8-loop/1"
ROOT = Path(__file__).resolve().parent
RESOURCES = ("api_usd", "gpu_h", "simulator_runs", "model_calls", "wall_s")
MAX_PER_ITERATION, MAX_FILE_BYTES = 3, 65536
RESERVED = re.compile(r"priv|contact|oracle|context", re.I)        # names the trace guard or the workspace layout would trip over


class Stop(Exception):
    pass


def canon(config):
    return json.dumps(config, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def _write_once(path, obj):
    with open(path, "x") as f:
        f.write(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, default=str, allow_nan=False) + "\n")


def _num(v):
    return type(v) in (int, float) and math.isfinite(v)


def check_evaluation(ev):
    """A trusted evaluation must have exactly this shape, with finite numbers; anything else is an evaluator fault, never repaired here."""
    ok = (isinstance(ev, dict) and set(ev) - {"provenance"} == {"instances", "objectives", "eligibility", "partition", "notes"} and isinstance(ev.get("provenance", {}), dict)
          and isinstance(ev["instances"], dict) and ev["instances"] and all(isinstance(k, str) and _num(v) for k, v in ev["instances"].items())
          and isinstance(ev["objectives"], dict) and set(ev["objectives"]) <= set(G.OBJECTIVES) and all(_num(v) for v in ev["objectives"].values())
          and isinstance(ev["eligibility"], dict) and set(ev["eligibility"]) == set(G.HARD) and all(isinstance(v, bool) for v in ev["eligibility"].values())
          and isinstance(ev["partition"], str) and isinstance(ev["notes"], str))
    if not ok:
        raise ValueError("malformed evaluation record")
    return ev


def check_resources(r):
    """Reported use must be finite and non-negative; a negative or non-numeric report is a fault, not a credit."""
    if not isinstance(r, dict) or not all(_num(r.get(k, 0)) and r.get(k, 0) >= 0 for k in RESOURCES):
        raise ValueError("malformed resource report")
    return {k: r.get(k, 0) for k in RESOURCES}


class Run:
    """<archive>/{candidates/<id>/..., evolution_summary.jsonl, rejected.jsonl, frontier.json, ledger.json, run.json}."""

    def __init__(self, archive, workspace, executor, evaluator, budget, seed=0, objectives=("acquisition_success", "api_usd", "gpu_h", "human_interventions"), meter=None, backend="stack"):
        self.dir, self.ws = Path(archive).resolve(), Path(workspace).resolve()
        if self.dir == self.ws or self.ws in self.dir.parents or self.dir in self.ws.parents:
            raise B.BoundaryError("the archive and the proposer workspace must be disjoint")
        try:
            I.TP.guard_path(self.dir / "candidates" / "c000_x" / "traces" / "session.jsonl")
        except I.TP.ProjectionError as e:
            raise B.BoundaryError(f"archive path would be refused by the trace guard: {e}") from None
        self.executor, self.evaluator, self.seed = executor, evaluator, seed
        self.objectives = {k: G.OBJECTIVES[k] for k in objectives}
        if "evaluate" in vars(evaluator):
            raise B.BoundaryError("the evaluator's evaluate method was replaced on the instance")
        files = [Path(inspect.getsourcefile(type(evaluator)))] + [Path(f) for f in getattr(evaluator, "data_files", [])]
        for f in files:
            f = f.resolve()
            if self.ws in f.parents or I.is_mutable(f):
                raise B.BoundaryError("the evaluator or its data is inside the mutable space")
        self.evaluator_id = {"name": evaluator.name, "files": {f.name: hashlib.sha256(f.resolve().read_bytes()).hexdigest() for f in files}}
        if not isinstance(budget, dict) or set(budget) != {"authorized_by", "api_usd", "gpu_h", "simulator_runs"} or not all(_num(budget[k]) and budget[k] >= 0 for k in ("api_usd", "gpu_h", "simulator_runs")):
            raise ValueError("budget: authorized_by, api_usd, gpu_h, simulator_runs (set by a person, never by a proposer)")
        self.budget, self.meter, self.backend = budget, meter, H.backend(backend)["name"]
        if meter is not None and (meter.budget != budget or self.ws in meter.path.resolve().parents or I.is_mutable(meter.path)):
            raise B.BoundaryError("the meter must carry this run's budget and live outside the mutable space")
        self.arch = I.Archive(self.dir / "candidates")
        (self.dir / "candidates").mkdir(parents=True, exist_ok=True)
        self.ws.mkdir(parents=True, exist_ok=True)
        head = {"version": VERSION, "seed": seed, "objectives": self.objectives, "budget": budget, "evaluator": self.evaluator_id, "hard_requirements": list(G.HARD), "editable_surface": H.SCHEMA,
                **({} if self.backend == "stack" else {"backend": self.backend}), **({} if meter is None else {"metered": True})}
        if not (self.dir / "run.json").exists():
            _write_once(self.dir / "run.json", head)
        elif json.loads((self.dir / "run.json").read_text()) != json.loads(json.dumps(head)):
            raise B.BoundaryError("this archive was created with another budget, seed, objective set or evaluator; a run is reopened only with the same ones")

    # ------------------------------------------------------------------ archive views
    def ids(self):
        return [e["id"] for e in sorted(self.arch.list(), key=lambda e: e["harness_config"]["order"])]

    def record(self, cid, name):
        p = self.dir / "candidates" / cid / name
        return json.loads(p.read_text()) if p.exists() else None

    def evals(self):
        return [self.record(c, "evaluation.json") for c in self.ids()]

    def spent(self):
        p = self.dir / "ledger.json"
        led = json.loads(p.read_text()) if p.exists() else {"entries": []}
        return {k: round(sum(e["resources"].get(k, 0) for e in led["entries"]), 6) for k in RESOURCES}

    def _charge(self, what, cid, resources):
        p = self.dir / "ledger.json"
        led = json.loads(p.read_text()) if p.exists() else {"budget": self.budget, "entries": []}
        led["entries"].append({"what": what, "candidate": cid, "resources": check_resources(resources)})
        p.write_text(json.dumps(led, indent=1) + "\n")

    def _within(self, bound):
        s, bound = (self.meter.committed() if self.meter else self.spent()), check_resources(bound)
        return all(s[k] + bound[k] <= self.budget[k] for k in ("api_usd", "gpu_h", "simulator_runs"))

    def _used(self, mark, reported):
        """What a step cost: the meter's settled rows since `mark` when there is a meter (the report is kept only for comparison)."""
        if self.meter is None:
            return check_resources(reported)
        u = self.meter.since(mark)
        return {**{k: u[k] for k in RESOURCES}, "tokens": u["tokens"], "not_ok": u["not_ok"], "disk_bytes": u["disk_bytes"], "by_kind": u["by_kind"], "self_reported": reported if isinstance(reported, dict) else None}

    # ------------------------------------------------------------------ integrity
    @staticmethod
    def _sha(data):
        return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()

    def _ledger_prefix(self, n=None):
        p = self.dir / "ledger.json"
        e = json.loads(p.read_text())["entries"] if p.exists() else []
        n = len(e) if n is None else n
        return n, self._sha(json.dumps(e[:n], sort_keys=True))

    def _seal(self, what, cid=None):
        p = self.dir / "integrity.jsonl"
        lines = p.read_text().splitlines() if p.exists() else []
        d = self.dir / "candidates" / cid if cid else None
        n, lsha = self._ledger_prefix()
        s = self.dir / "evolution_summary.jsonl"
        row = {"n": len(lines), "what": what, "candidate": cid, "files": {str(f.relative_to(d)): self._sha(f.read_bytes()) for f in sorted(d.rglob("*")) if f.is_file()} if d else {},
               "ledger_entries": n, "ledger_prefix_sha256": lsha, "summary_lines": len(s.read_text().splitlines()) if s.exists() else 0, "summary_sha256": self._sha(s.read_bytes()) if s.exists() else None,
               "meter_head": self.meter.head() if self.meter else None, "finalized_sha256": self._sha((self.dir / "finalized.json").read_bytes()) if what == "finalize" else None,
               "prev": self._sha(lines[-1]) if lines else "0" * 64}
        with open(p, "a") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    def verify(self):
        """Problems found when every seal is recomputed (empty = the archive is what was sealed). Checks the chain, every
        candidate's file set and hashes, that each sealed ledger prefix is still the ledger's prefix, that the summary
        rows sealed are unchanged, and that no candidate exists without a seal."""
        p = self.dir / "integrity.jsonl"
        lines = p.read_text().splitlines() if p.exists() else []
        bad, prev, sealed = [], "0" * 64, set()
        summ = (self.dir / "evolution_summary.jsonl").read_text().splitlines(True) if (self.dir / "evolution_summary.jsonl").exists() else []
        for i, line in enumerate(lines):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                return [f"seal {i}: not JSON"]
            if r.get("prev") != prev or r.get("n") != i:
                bad.append(f"seal {i}: chain broken")
            prev = self._sha(line)
            if r["candidate"]:
                d = self.dir / "candidates" / r["candidate"]
                now = {str(f.relative_to(d)): self._sha(f.read_bytes()) for f in sorted(d.rglob("*")) if f.is_file()} if d.is_dir() else {}
                if now != r["files"]:
                    bad.append(f"{r['candidate']}: files differ from the seal ({sorted(set(now) ^ set(r['files'])) or sorted(k for k in now if now[k] != r['files'][k])})")
                sealed.add(r["candidate"])
            if self._ledger_prefix(r["ledger_entries"]) != (r["ledger_entries"], r["ledger_prefix_sha256"]):
                bad.append(f"seal {i}: the ledger no longer starts with the sealed entries")
            if r["summary_sha256"] is not None and self._sha("".join(summ[:r["summary_lines"]])) != r["summary_sha256"]:
                bad.append(f"seal {i}: the summary rows differ from the seal")
            if r["what"] == "finalize" and (not self.finalized() or self._sha((self.dir / "finalized.json").read_bytes()) != r["finalized_sha256"]):
                bad.append("finalized.json differs from its seal")
        present = {d.name for d in (self.dir / "candidates").iterdir() if d.is_dir()}
        if present != sealed:
            bad.append(f"candidates without a seal or seals without a candidate: {sorted(present ^ sealed)}")
        if self.finalized() and not any(json.loads(l)["what"] == "finalize" for l in lines):
            bad.append("finalized.json has no seal")
        if self.meter is not None:
            import m8_meter
            try:
                m8_meter.read(self.meter.path)
                rows = {self._sha(l) for l in self.meter.path.read_text().splitlines()}
                if any(json.loads(l)["meter_head"] not in rows for l in lines):
                    bad.append("meter ledger: a sealed state of the ledger is no longer part of it")
            except m8_meter.LedgerError as e:
                bad.append(f"meter ledger: {e}")
        return bad

    def _verified(self):
        bad = self.verify()
        if bad:
            raise B.BoundaryError(f"archive integrity: {bad[:3]}")

    def reconstruct_frontier(self):
        """The frontier rebuilt from the sealed evaluations only, and whether the stored frontier.json equals it."""
        bad = self.verify()
        built = None if bad else self._frontier_obj()
        p = self.dir / "frontier.json"
        return {"integrity_problems": bad, "frontier": built, "stored_equals_reconstruction": built is not None and p.exists() and json.loads(p.read_text()) == json.loads(json.dumps(built)),
                "frontier_sha256": None if built is None else self._sha(json.dumps(built, sort_keys=True))}

    def finalized(self):
        return (self.dir / "finalized.json").exists()

    # ------------------------------------------------------------------ steps
    def select(self, iteration):
        """Step 1 / 8: GEPA Pareto sampling over eligible candidates; None when nothing is eligible."""
        self._verified()
        i = G.select_parent(self.evals(), self.seed + iteration, self.objectives)
        return None if i is None else self.ids()[i]

    def context(self, dest, parent):
        """Step 2: a read-only COPY of what a proposer may see. Search-partition results and projected evidence of
        archived candidates only; nothing protected, nothing final, never the archive itself. EVERY file is scanned on
        the way out (keys and strings); a file with any finding is withheld and listed."""
        dest = B.inside(dest, self.ws)
        self._verified()
        shutil.rmtree(dest, ignore_errors=True)
        (dest / "candidates").mkdir(parents=True)
        skipped = []

        def put(src, rel, cid, text=None, trace=False):
            try:
                if trace:
                    I.admit_trace(src)
                raw = src.read_text() if text is None else text
                try:
                    docs = [json.loads(raw)]
                except json.JSONDecodeError:
                    docs = [json.loads(l) for l in raw.split("\n") if l.strip()] if rel.endswith((".json", ".jsonl")) else [raw]
                found = sorted({c for d in docs for c in B.scan_obj(d)})
                if found:
                    raise B.BoundaryError(str(found))
            except Exception as e:  # noqa: BLE001  (a file that fails any check is withheld, and that is recorded)
                skipped.append({"candidate": cid, "file": rel.split("/", 2)[-1] if cid else rel, "why": type(e).__name__})
                return
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).write_text(raw)

        for cid in self.ids():
            d = self.dir / "candidates" / cid
            (dest / "candidates" / cid).mkdir()
            for name in ("evaluation.json", "resources.json"):
                if (d / name).exists():
                    put(d / name, f"candidates/{cid}/{name}", cid)
            for name, text in self.arch.source(cid).items():
                put(None, f"candidates/{cid}/{name}", cid, text=text)
            for rel in self.arch.traces(cid):
                put(d / rel, f"candidates/{cid}/{rel}", cid, trace=True)
        for name in ("evolution_summary.jsonl", "frontier.json"):
            if (self.dir / name).exists():
                put(self.dir / name, name, None)
        pc = json.loads(self.arch.source(parent)["harness.json"]) if parent else {}
        text, rec = H.build_context(pc, H.backend(self.backend)["lineage"])
        (dest / "m7_retrieval.txt").write_text(text)
        index = {"version": VERSION, "suggested_parent": parent, "candidates": self.ids(), "editable_surface": {"schema": H.SCHEMA, "text_keys": H.TEXT_KEYS, "limit_keys_max": {k: H.A1.DEFAULTS[k] for k in H.LIMIT_KEYS},
                 "retrieval_levels": list(H.EXP.LEVELS), "context_sections": list(H.SECTIONS)}, "m7_retrieval": rec, "withheld": skipped,
                 "not_included": "protected partitions, confirmatory results, restricted records, the archive itself, evaluator and scorer source",
                 "write": {"pending_eval.json": "{candidates: [{name, hypothesis, axis, parent, harness}]}", "max_candidates": MAX_PER_ITERATION, "harness_file": "<name>/harness.json"}}
        (dest / "context.json").write_text(json.dumps(index, indent=1) + "\n")
        return index

    def admit(self, it_dir, c):
        """Steps 3-4: one proposed candidate -> config, or an exception naming the refusal. Default deny throughout."""
        if not isinstance(c, dict) or set(c) != {"name", "hypothesis", "axis", "parent", "harness"} or not all(isinstance(v, str) for v in c.values()):
            raise H.Invalid("proposal: exactly name, hypothesis, axis, parent, harness (strings)")
        if not H.ID.match(c["name"]) or RESERVED.search(c["name"]) or B.scan_text(c["name"]):
            raise H.Invalid("proposal: name (lower-case identifier of at most 58 characters, no reserved word)")
        if not c["hypothesis"].strip() or len(c["hypothesis"]) > 1000 or not c["axis"].strip() or len(c["axis"]) > 40 or B.scan_text(c["hypothesis"] + " " + c["axis"]):
            raise H.Invalid("proposal: name / hypothesis / axis")
        if c["harness"] != f"{c['name']}/harness.json":
            raise B.BoundaryError("harness: must be exactly <name>/harness.json")
        ev = dict(zip(self.ids(), self.evals()))
        if c["parent"] not in ev or ev[c["parent"]] is None or self.ids().index(c["parent"]) not in G.eligible(self.evals()):
            raise H.Invalid("parent: not an archived candidate that passes the hard requirements")
        raw = B.read_small(it_dir / c["harness"], it_dir, MAX_FILE_BYTES)
        p = B.inside(it_dir / c["harness"], it_dir)
        if ROOT in self.ws.parents and not I.is_mutable(p):
            raise B.BoundaryError("harness: outside the mutable candidate directory")
        extra = sorted(str(f.relative_to(p.parent)) for f in p.parent.rglob("*") if f != p)
        if extra:
            raise B.BoundaryError(f"candidate directory holds {len(extra)} entr{'y' if len(extra) == 1 else 'ies'} outside the editable surface")
        config = H.validate(json.loads(raw.decode("utf-8")))
        if any(H.sha(H.normal(config)) == e["harness_config"]["normal_sha256"] for e in self.arch.list()):
            raise H.Invalid("duplicate of an archived configuration")
        return config

    def _shape(self, ev):
        """The instance set and the partition are fixed by the first usable evaluation of the run."""
        p = self.dir / "evaluation_shape.json"
        shape = {"instances": sorted(ev["instances"]), "partition": ev["partition"]}
        if not p.exists():
            _write_once(p, shape)
        return json.loads(p.read_text()) == shape

    def _evaluate_and_archive(self, name, config, parent, proposal, iteration):
        """Steps 5-7. Execution and evaluation are separate trusted objects; the record is written once."""
        if self.finalized():
            raise Stop("finalized")
        config = H.validate(config)
        cid = f"c{len(self.ids()):03d}_{name}"
        if not I.ID.match(cid) or not H.ID.match(name) or RESERVED.search(name):
            raise H.Invalid("candidate name")
        bound = self.executor.bound()
        eb = check_resources(self.evaluator.bound()) if hasattr(self.evaluator, "bound") else dict.fromkeys(RESOURCES, 0)
        if not self._within({k: check_resources(bound)[k] + eb[k] for k in RESOURCES}):
            raise Stop(f"budget: the next execution and its evaluation could need {bound} + {eb}, spent {self.spent()}, authorized {self.budget}")
        work = self.dir / "work" / cid
        work.mkdir(parents=True)
        t, mark = time.time(), self.meter.mark() if self.meter else 0
        try:
            ex = self.executor.execute(cid, config, work)
            ex = {**ex, "resources": self._used(mark, ex.get("resources")), "status": ex["status"] if ex["status"] in ("ok", "failed") else "failed"}
        except Exception as e:  # noqa: BLE001  (an executor fault is charged at its bound and recorded; it never ends the run silently)
            ex = {"status": "failed", "resources": self._used(mark, {**bound, "wall_s": round(time.time() - t, 2)}), "evidence_dir": None, "record": {"fault": type(e).__name__}}
        self._charge("inner: acquisition execution", cid, {k: ex["resources"][k] for k in RESOURCES})
        mark, ev_used = self.meter.mark() if self.meter else 0, None
        try:
            ev = check_evaluation(self.evaluator.evaluate(cid, config, ex))
            ev["objectives"] = {**ev["objectives"], "api_usd": ex["resources"]["api_usd"], "gpu_h": ex["resources"]["gpu_h"], "human_interventions": ex.get("human_interventions", 0)}
            if B.scan_obj({k: ev[k] for k in ("instances", "partition", "notes")}):
                ev["notes"] = "notes withheld: free-text finding"
            if B.scan_obj(ev.get("provenance", {})):
                ev["provenance"] = {"withheld": "free-text finding"}
        except Exception as e:  # noqa: BLE001  (an evaluator fault makes the candidate ineligible; it is never scored by hand)
            ev = {"instances": {}, "objectives": {}, "eligibility": dict.fromkeys(G.HARD, False), "partition": "none", "notes": f"evaluation failed: {type(e).__name__}"}
        if ev["instances"] and (ex["status"] != "ok" or not self._shape(ev)):       # enforced here, whatever the evaluator says
            why = "execution did not complete" if ex["status"] != "ok" else "instance set or partition differs from the run's"
            ev = {**ev, "eligibility": {**ev["eligibility"], "engineering_integrity": False}, "notes": f"{ev['notes']}; {why}"}
        if self.meter is not None:                                      # the evaluator's own simulator and model use, metered like everything else
            ev_used = self._used(mark, None)
            self._charge("trusted: evaluation", cid, {k: ev_used[k] for k in RESOURCES})
        evidence = ex.get("evidence_dir")
        try:
            for f in (sorted(x for x in Path(evidence).rglob("*") if x.is_file()) if evidence else []):
                I.admit_trace(f)
            if evidence and B.scan_tree(evidence)["findings"]:
                raise B.BoundaryError("free-text finding in execution evidence")
        except Exception as e:  # noqa: BLE001  (evidence that is not a clean projection is not archived, and the candidate cannot be eligible)
            evidence, ev = None, {**ev, "eligibility": {**ev["eligibility"], "information_boundary": False}, "notes": f"{ev['notes']}; evidence refused: {type(e).__name__}"}
        ptext = canon(json.loads(self.arch.source(parent)["harness.json"])) if parent else canon({})
        diff = "".join(difflib.unified_diff(ptext.splitlines(True), canon(config).splitlines(True), f"{parent or 'H0'}/harness.json", f"{cid}/harness.json"))
        meta = {"order": len(self.ids()), "iteration": iteration, "parent": parent, "config_sha256": H.sha(config), "normal_sha256": H.sha(H.normal(config)), "proposal": proposal,
                "provenance": proposal.get("provenance", "proposer"), "h0_baseline_manifest_sha256": hashlib.sha256(I.H0.read_bytes()).hexdigest(), "harness_schema": H.SCHEMA, "loop": VERSION}
        self.arch.add(cid, parent, {"harness.json": canon(config), "source.diff": diff}, meta, traces_dir=evidence, objectives=ev["objectives"])
        d = self.dir / "candidates" / cid
        _write_once(d / "evaluation.json", {**ev, "evaluator": self.evaluator_id, "candidate": cid})
        _write_once(d / "resources.json", {"inner": ex["resources"], "outer": proposal.get("resources", {}), **({} if ev_used is None else {"evaluation": ev_used}), "execution_status": ex["status"],
                                           "execution_record": ex.get("record", {}), "wall_s": round(time.time() - t, 2)})
        shutil.rmtree(work, ignore_errors=True)
        row = {"iteration": iteration, "candidate": cid, "parent": parent, "axis": proposal.get("axis"), "hypothesis": proposal.get("hypothesis"), "eligible": all(ev["eligibility"].values()),
               "aggregate": round(G.aggregate(ev), 4) if ev["instances"] else None, "objectives": ev["objectives"], "execution": ex["status"]}
        with open(self.dir / "evolution_summary.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        self._seal("candidate", cid)
        self._frontier()
        return cid

    def _frontier_obj(self):
        ids, evs = self.ids(), self.evals()
        front = G.frontier(evs, self.objectives)
        return {"eligible": [ids[i] for i in G.eligible(evs)], "ineligible": [ids[i] for i in range(len(ids)) if i not in G.eligible(evs)],
                "parent_pool_weights": {ids[i]: w for i, w in G.pool(evs, self.objectives).items()}, "best_aggregate": None if G.best(evs) is None else ids[G.best(evs)],
                "fronts": {f"{k[0]}:{k[1]}": sorted(ids[i] for i in v) for k, v in sorted(front.items())}}

    def _frontier(self):
        (self.dir / "frontier.json").write_text(json.dumps(self._frontier_obj(), indent=1) + "\n")

    def _reject(self, iteration, name, why):
        """Not copied into any proposer context. The reason is the exception type and its fixed message, cut short."""
        with open(self.dir / "rejected.jsonl", "a") as f:
            f.write(json.dumps({"iteration": iteration, "name": str(name)[:58], "why": str(why)[:200], "executed": False}) + "\n")

    # ------------------------------------------------------------------ the loop
    def baseline(self, baselines):
        """Phase 0: the fixed starting harnesses, in order (H0 first). Each is validated, executed and evaluated like a candidate."""
        for name, config in baselines:
            parent = None if not self.ids() else self.ids()[0]
            self._evaluate_and_archive(name, config, parent, {"name": name, "hypothesis": "baseline", "axis": "baseline", "provenance": "fixed baseline (not proposed)"}, 0)

    def iterate(self, proposer, iterations, patience=2, execute=True):
        """Steps 1-8, `iterations` times. Returns why it stopped. With execute=False an admitted candidate is recorded
        and not run (a pipeline check that must not start a second acquisition session)."""
        empty = 0
        start = max([json.loads(l)["iteration"] for l in (self.dir / "evolution_summary.jsonl").read_text().splitlines()] + [0]) if (self.dir / "evolution_summary.jsonl").exists() else 0
        for it in range(start + 1, start + iterations + 1):
            if self.finalized():
                return "finalized: use a new run to continue"
            parent = self.select(it)
            if parent is None:
                return "no candidate passes the hard requirements"
            try:
                if not self._within(proposer.bound()):
                    return f"budget: the proposer could need {proposer.bound()}"
            except ValueError:
                return "stopped: the proposer reported a malformed resource bound"
            it_dir = self.ws / f"iter{it:03d}"
            if it_dir.is_symlink() or it_dir.is_file():                 # left there by an earlier proposer round
                it_dir.unlink()
            shutil.rmtree(it_dir, ignore_errors=True)
            if it_dir.exists():
                return f"stopped: the workspace entry {it_dir.name} could not be cleared"
            it_dir.mkdir(parents=True)
            index = self.context(it_dir / "context", parent)
            mark = self.meter.mark() if self.meter else 0
            try:
                used = self._used(mark, proposer.propose(it_dir, index) or {})
            except ValueError:
                return "stopped: the proposer reported malformed resource use"
            except Exception as e:  # noqa: BLE001  (a proposer fault costs what the meter settled; the iteration proposes nothing)
                if self.meter is None:
                    raise
                used = {**self._used(mark, None), "fault": type(e).__name__}
            self._charge("outer: proposer", None, {k: used[k] for k in RESOURCES})
            admitted = 0
            try:
                pend = json.loads(B.read_small(it_dir / "pending_eval.json", it_dir, MAX_FILE_BYTES).decode("utf-8"))["candidates"]
                if not isinstance(pend, list) or len(pend) > MAX_PER_ITERATION:
                    raise H.Invalid(f"pending_eval.json: a list of at most {MAX_PER_ITERATION} candidates")
            except Exception as e:  # noqa: BLE001
                self._reject(it, "pending_eval.json", f"{type(e).__name__}: {e}" if isinstance(e, (H.Invalid, B.BoundaryError)) else type(e).__name__)
                pend = []
            for c in pend:
                try:
                    config = self.admit(it_dir, c)
                except Exception as e:  # noqa: BLE001  (refused: recorded, never executed)
                    self._reject(it, c.get("name") if isinstance(c, dict) and isinstance(c.get("name"), str) and H.ID.match(c["name"]) and not B.scan_text(c["name"]) else "(name withheld)",
                                 f"{type(e).__name__}: {e}" if isinstance(e, (H.Invalid, B.BoundaryError)) else type(e).__name__)
                    continue
                if not execute:
                    self._reject(it, c["name"], "admitted by every check; not executed (admit-only iteration)")
                    admitted += 1
                    continue
                try:
                    self._evaluate_and_archive(c["name"], config, c["parent"], {**c, "resources": used, "provenance": f"proposer {getattr(proposer, 'name', type(proposer).__name__)}; suggested parent {parent}"}, it)
                except Stop as e:
                    return str(e)
                admitted += 1
            empty = 0 if admitted else empty + 1
            if empty >= patience:
                return f"no admissible candidate in {patience} consecutive iterations"
        return f"{iterations} iterations completed"

    def finalize(self, protocol_path=None, partition_label="to be declared in a frozen confirmatory protocol"):
        """Close the search and write the request for the trusted confirmatory evaluation. Chooses the candidate from
        search-partition results only; runs nothing; after this the run accepts no further candidates."""
        self._verified()
        ids, evs = self.ids(), self.evals()
        b = G.best(evs)
        out = {"status": "complete", "selected": None if b is None else ids[b], "selection_rule": "highest search-partition aggregate among candidates passing every hard requirement",
               "pareto_pool": [ids[i] for i in G.pool(evs, self.objectives)], "spent": self.spent(), **({} if self.meter is None else {"meter_total": self.meter.since(0)}), "budget": self.budget,
               "request": I.evaluation_request(ids[b], protocol_path, partition_label) if b is not None and protocol_path else
               {"status": "not requested: no frozen confirmatory protocol was named", "partition": partition_label, "verdict": None}}
        _write_once(self.dir / "finalized.json", out)
        self._seal("finalize")
        return out


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "mock":
        import m8_mock
        out = json.dumps(m8_mock.cycle(sys.argv[2]), indent=1) + "\n"
        (ROOT / "docs/scale001/m8" / f"mock_cycle_{sys.argv[2]}.json").write_text(out)      # a file: the coder modules redirect stdout
        sys.stderr.write(out)
    else:
        sys.exit(__doc__)
