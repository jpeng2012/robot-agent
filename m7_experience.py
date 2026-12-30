#!/usr/bin/env python3
"""SCALE001-M7-R1: structured acquisition experiences and lineage-specific failure-diagnosis memory, DERIVED from the
existing records (pure Python; no model call, no simulator).

Three levels, kept apart (ExpeL and Agent Workflow Memory keep trajectories beside the insights / workflows drawn from
them; our own history adds that generic insights failed twice and lineage-specific records helped three times):
  level 1  raw evidence        the records themselves, referenced by path and sha256 (never copied, never edited)
  level 2  experiences         one per acquisition stage: objective, lineage, candidate, failure, diagnosis, repair,
                               result, resources, human intervention, decision, limitations
           failures            typed failure signatures with diagnosis status, causal attribution and repair outcome
  level 3  lessons             abstract statements that MUST cite level-2 ids; never returned without them

Every statement carries what it is: measured | association | hypothesis | recommendation. A diagnosis has a status:
established | hypothesis | rejected_hypothesis | undetermined; a rejected hypothesis is kept (so it is not proposed
again) and is always returned with a warning, never as a fact. A failure has a level that keeps direct
provider-action failures apart from execution-contract, system-level, perception, acquisition-process,
infrastructure and orchestrator-diagnosis failures.

The source of all content is docs/scale001/m7/experience_sources.json, a pointer spec resolved and verified by the
same builder as the capability library. No code of ExpeL or AWM is used.

  .venv/bin/python m7_experience.py build | check"""
import json
import sys

import m7_capability_record as CR
import m7_library as LIB
from m7_library_access import tokens

SPEC = "docs/scale001/m7/experience_sources.json"
OUT = LIB.ROOT / "docs/scale001/m7/experience/experience.json"
EPISTEMIC = ("measured", "association", "hypothesis", "recommendation")
FIELDS = ("objective", "candidate_lineage", "candidate_implementation", "observed_failure", "attempted_diagnosis", "proposed_repair", "actual_repair_operation", "evaluation_result",
          "resource_usage", "human_intervention", "final_decision", "known_limitations")
NEEDS_EPISTEMIC = ("observed_failure", "attempted_diagnosis", "proposed_repair", "actual_repair_operation", "evaluation_result")
LEVELS = ("provider_action", "execution_contract", "system_level", "perception", "acquisition_process", "infrastructure", "orchestrator_diagnosis")
DIAGNOSIS = ("established", "hypothesis", "rejected_hypothesis", "undetermined")
REPAIR = ("worked", "failed", "partially", "not_attempted", "not_evaluated")
INTERVENTIONS = ("authorization_or_decision", "live_repair_or_mitigation", "authoring", "diagnosis_correction")
WARN = "REJECTED HYPOTHESIS: recorded so that it is not proposed again; do not use it as a fact"


def build():
    b = LIB.Builder()
    spec = b.load(SPEC)
    al = spec["aliases"]
    lib_ids = set(LIB.Builder().build()["records"])

    def field(f):
        out = b.field({k: v for k, v in f.items() if k != "epistemic"}, al, None)
        if not CR.is_unavailable(out) and not out["basis"]:
            raise LIB.BuildError("a value needs a non-empty basis")
        return {**out, "epistemic": f["epistemic"]} if "epistemic" in f and not CR.is_unavailable(out) else out

    def text(s):                                         # a diagnosis / repair text may itself be a pointer
        return b.ref(s, al, None)[1] if LIB.LOOKS_LIKE_REF.match(s) else s

    exps = {}
    for eid, x in spec["experiences"].items():
        f = {}
        for k in FIELDS:
            if k not in x["fields"]:
                raise LIB.BuildError(f"{eid}: field {k} missing (use an explicit unavailable)")
            if k == "human_intervention":
                items = []
                for it in x["fields"][k]["items"]:
                    bas, val = b.ref(it["ref"], al, None)
                    if it["type"] not in INTERVENTIONS:
                        raise LIB.BuildError(f"{eid}: intervention type {it['type']}")
                    items.append({"type": it["type"], "evidence": val if val is not None else bas["text"], "basis": bas})
                f[k] = {"count_documented": len(items), "count_is": "lower bound: documented events only; human time UNAVAILABLE", "items": items}
            else:
                f[k] = field(x["fields"][k])
                if k in NEEDS_EPISTEMIC and not CR.is_unavailable(f[k]) and f[k].get("epistemic") not in EPISTEMIC:
                    raise LIB.BuildError(f"{eid}.{k}: needs an epistemic label")
        exps[eid] = {"id": eid, "stage": x["stage"], "lineage": x["lineage"], "fields": f}
    fails = {}
    for fid, x in spec["failures"].items():
        d, r = x["diagnosis"], x["repair"]
        if x["level"] not in LEVELS or d["status"] not in DIAGNOSIS or r["outcome"] not in REPAIR or x["observed"].get("epistemic") not in EPISTEMIC:
            raise LIB.BuildError(f"{fid}: level / diagnosis status / repair outcome / epistemic label")
        if set(x["experiences"]) - set(exps) or set(x["capabilities"]) - lib_ids:
            raise LIB.BuildError(f"{fid}: unknown experience or capability id")
        if not d["basis"] or not r["basis"]:
            raise LIB.BuildError(f"{fid}: diagnosis and repair need a non-empty basis")
        fails[fid] = {"id": fid, "signature": x["signature"], "lineage": x["lineage"], "capabilities": x["capabilities"], "level": x["level"], "stage": x["stage"], "observed": field(x["observed"]),
                      "diagnosis": {"status": d["status"], "text": text(d["text"]), "basis": [b.ref(s, al, None)[0] for s in d["basis"]], **({"warning": WARN} if d["status"] == "rejected_hypothesis" else {})},
                      "causal_attribution": x["causal_attribution"],
                      "repair": {"operation": r.get("operation", "none"), "outcome": r["outcome"], "basis": [b.ref(s, al, None)[0] for s in r["basis"]]}, "experiences": x["experiences"]}
    lessons = {}
    for lid, x in spec["lessons"].items():
        if x["epistemic"] not in EPISTEMIC[2:] or not x["supports"] or set(x["supports"]) - set(exps) - set(fails):
            raise LIB.BuildError(f"{lid}: a lesson is a hypothesis or a recommendation and must cite existing level-2 ids")
        lessons[lid] = {"id": lid, **x}
    return {"schema": "m7-experience/1",
            "curated_text": "signature, causal_attribution, repair.operation, a literal diagnosis text and a lesson statement are the curator's wording, anchored by the cited basis "
                            "but NOT machine-checked against it; extracted values (kind 'extracted') are copied from the records",
            "human_intervention_definition": spec["human_intervention_definition"], "level_1_raw_evidence": dict(sorted(b.sources.items())),
            "level_2_experiences": exps, "level_2_failures": fails, "level_3_lessons": lessons}


def text_of():
    return json.dumps(build(), indent=1, sort_keys=True, ensure_ascii=False) + "\n"


class Memory:
    """Retrieval of concrete prior failures and repairs. A query must name a lineage, a capability or a signature:
    there is no 'give me the general lessons' call."""

    def __init__(self, data=None):
        self.d = data or json.loads(OUT.read_text())

    def failures(self, lineage=None, capability=None, signature=None, level=None, k=5):
        if not (lineage or capability or signature):
            raise ValueError("name a lineage, a capability id or a failure signature")
        q, hits = tokens(signature or ""), []
        for f in self.d["level_2_failures"].values():
            if (lineage and f["lineage"] != lineage) or (capability and capability not in f["capabilities"]) or (level and f["level"] != level):
                continue
            n = len(q & tokens([f["signature"], f["diagnosis"]["text"]])) if signature else 1
            if n:
                hits.append((-n, f["id"], f))
        return [f for *_, f in sorted(hits, key=lambda h: h[:2])][:k]

    def experiences(self, lineage):
        return [e for e in self.d["level_2_experiences"].values() if e["lineage"] == lineage]

    def lessons_for(self, entries):
        """Lessons supported by the given level-2 entries, each returned WITH the supporting ids that were retrieved."""
        ids = {e["id"] for e in entries}
        return [{**l, "supported_here_by": sorted(ids & set(l["supports"]))} for l in self.d["level_3_lessons"].values() if ids & set(l["supports"])]


def render(failures):
    """Plain text for a prompt or a report (the research_memory.render layout with status and level made explicit)."""
    out = []
    for f in failures:
        d = f["diagnosis"]
        out.append(f"[{f['id']}] lineage {f['lineage']}; level {f['level']}; stage {f['stage']}\n  Signature: {f['signature']}\n  Observed ({f['observed']['epistemic']}): {json.dumps(f['observed']['value'], ensure_ascii=False)[:300]}\n"
                   f"  Diagnosis ({d['status']}): {d['text']}" + (f"\n  !! {d['warning']}" if "warning" in d else "") +
                   f"\n  Cause: {f['causal_attribution']}\n  Repair: {f['repair']['operation']} -> {f['repair']['outcome']}")
    return "\n".join(out)


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text_of())
        d = json.loads(OUT.read_text())
        print({k: len(v) for k, v in d.items() if isinstance(v, dict)})
    elif sys.argv[1:] == ["check"]:
        same = OUT.exists() and OUT.read_text() == text_of()
        print({"identical": same})
        sys.exit(0 if same else 1)
    else:
        sys.exit(__doc__)
