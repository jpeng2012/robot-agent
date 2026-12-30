#!/usr/bin/env python3
"""SCALE001-M4-R0: park the hanging_mug perception/recovery lineage in a DOCS-SCOPED registry copy
(docs/scale001/m4r0/lineage_registry/lifecycle.json), assembled from copies of the historical lifecycle records.
The originals, the active task registry and every provider state are unchanged; nothing is promoted or deleted.

  python3 scale001_m4r0_park.py"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import ag_lineage_park as P  # noqa: E402

REG = ROOT / "docs/scale001/m4r0/lineage_registry"
SRC = [ROOT / "docs/scale001/p1r1/registry_lifecycle.json", ROOT / "docs/scale001/p2/registry_lifecycle.json"]
EVIDENCE = {"m3_lineage_report": "docs/scale001/m4r0/m3_lineage.md", "m3": "docs/scale001_m3_results.md", "r0": "docs/scale001_m3r0_results.md", "p1": "docs/scale001_m3p1_results.md",
            "r1": "docs/scale001_m3p1r1_results.md", "d1": "docs/scale001_m3p1d1_results.md", "p2": "docs/scale001_m3p2_session_results.md", "a1": "docs/scale001_m3p2a1_results.md",
            "s0": "docs/scale001_m3p2s0_results.md", "transcripts": ["docs/scale001/m3/b_session/", "docs/scale001/p1/session/", "docs/scale001/p1r1/session/", "docs/scale001/p2/session/transcript.jsonl"]}
LEDGER = {"paid_api_usd_estimated": {"m3": 1.6263, "p1": 1.6348, "r1": 3.4725, "p2": 2.6489, "total": 9.3825}, "gpu_h_recorded": {"m3": 3.31, "r0": 0.0, "p1": 1.81, "r1": 0.0, "d1": 0.248, "p2_prep_and_a1": 0.403, "s0": 0.856},
          "note": "estimates from token usage and list prices, not billed amounts; GPU = recorded process wall time"}


def build():
    shutil.rmtree(REG, ignore_errors=True)
    REG.mkdir(parents=True)
    a, b = (json.loads(f.read_text()) for f in SRC)
    lc = {"providers": {**a["providers"], **b["providers"]}, "deficiencies": a.get("deficiencies", {}), "interfaces": a.get("interfaces", {}), "applicability": a.get("applicability", {}),
          "events": a.get("events", []) + [{"event": "assembled_copy", "from": [str(f.relative_to(ROOT)) for f in SRC],
                                            "note": "M4-R0 docs-scoped copy for the parked-lineage record; originals and the active task registry unchanged"}]}
    (REG / "lifecycle.json").write_text(json.dumps(lc, indent=1) + "\n")
    kw = dict(evidence=EVIDENCE, ledger=LEDGER, by="human: SCALE001-M4-R0 instruction (2026-12-04)")
    P.park(REG, "recover_failed_engagement", ["repeated_validation_failure", "dependency_depth", "declining_downstream_benefit"], providers=["cap_b34f2d2ecb13"],
           useful_behaviour=["bounded handoff, validated action chunks and abstention under the M3 runtime (engineering gate PASS)"],
           unresolved=["no object-state change under control (0 grasps / lifts in 11 invocations)", "requires localize_object and estimate_fixture_geometry, both unsatisfied"],
           reopen_if=["validated localize_object and estimate_fixture_geometry providers exist", "an oracle-assisted regrasp on hanging_mug shows a downstream gain"], **kw)
    P.park(REG, "localize_object", ["repeated_validation_failure", "insufficient_observation", "dependency_depth"], providers=["cap_b08ea4845d47", "cap_f23f5ecffa1a"],
           useful_behaviour=["v6 dev median 9.8 mm on visible items; v3 absent abstention 1.00 (rejected providers; components unvalidated)"],
           unresolved=["p90 220-227 mm from post-release tracking failures", "requires detect_object_rgbd, estimate_object_center and possibly track_object"],
           reopen_if=["a validated detect_object_rgbd provider exists", "a declared tracking dependency is available"], **kw)
    P.park(REG, "detect_object_rgbd", ["repeated_validation_failure", "insufficient_observation", "resource_or_latency"], providers=["cap_83a418365880"],
           useful_behaviour=["v4 dev PASS; recall 0.90-0.93 vs B1 0.33-0.35 (rejected provider)"],
           unresolved=["confirmation absent_rejection 0.897 < 0.95 (robot links, switch)", "no identity cue within the 0.10 s latency budget (S0: Reference C 36/39; ResNet-18 p95 0.106 s)"],
           reopen_if=["an identity cue separating the residual false detections within the latency budget is validated", "a runtime-hosted model service is declared and approved"], **kw)
    out = json.loads((REG / "lifecycle.json").read_text())
    print(json.dumps({f: (r["state"], r["providers_at_parking"]) for f, r in out["parked"].items()}))


if __name__ == "__main__":
    build()
