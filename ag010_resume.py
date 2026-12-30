#!/usr/bin/env python3
"""AG010: resume the private evaluation of a run whose process died after its conversation had ended (infrastructure
deviation: the workstation restarted on 2026-11-28 17:55 while two P1 retrieval runs were in private selection).

The conversation's record (synthesis.json, written before selection) and the frozen candidates are kept as they are.
The run's cost is booked first, once. Then the frozen candidates are selected on the private instances and the
selected one is evaluated on the reserve instances by ag010_coder's own code, from the start: the interrupted
selection log is kept beside the new one and nothing from it is reused. Nothing is synthesized; no model is called.

  uv run python ag010_resume.py book|evaluate <run_dir> family=retrieval procedure=docs/agent_ag010/procedure_p1.json"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag006_coder as C6  # noqa: E402
import ag010_coder as C10  # noqa: E402
from ag010_finalize import Finished  # noqa: E402
from robot_agent.isolation import verify_frozen  # noqa: E402

LEDGER, WHY = ROOT / "traces/campaign/ledger.json", "process ended by a workstation restart during private selection; evaluation resumed from the frozen candidates"


def book(d, family, proc):
    out, led = json.loads((d / "synthesis.json").read_text()), json.loads(LEDGER.read_text())
    if any(Path(e["run_dir"]).resolve() == d.resolve() for e in led["entries"]):
        sys.exit("this run's cost is already in the ledger")
    print(C6.C5.record_cost(str(LEDGER), f"AG010 synthesis ({family}, {proc.get('name')}; booked after the restart)", float(out["estimated_cost_usd"]), str(d), out))


def evaluate(d, family, proc):
    out = json.loads((d / "synthesis.json").read_text())
    if "selection" in out or (d / "private" / "reserve.jsonl").exists():
        sys.exit("this run is already evaluated")
    (d / "synthesis_before_selection.json").write_text(json.dumps(out, indent=1) + "\n")
    for f in (d / "private").glob("selection_server.jsonl*"):
        f.rename(f.with_name(f.name.replace("selection_server", "selection_server_interrupted")))
    pr, sel, res = C10.configure(family)
    syn = C10.Synthesis(d, Finished(d / "server.jsonl"), proc, family, sel, res, model_step=lambda *a: None)
    syn.versions = out["versions"]
    C10.freeze = lambda programs, note="": verify_frozen(programs)          # frozen before the interrupted selection; verified, not refrozen
    out["evaluation_resumed"] = WHY
    out = syn.finalize(out)
    print(json.dumps({k: out.get(k) for k in ("end", "turns", "estimated_cost_usd", "final_program", "registrable", "reserve", "isolation")}, indent=1, default=str))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if "=" not in x]
    kw = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    if len(a) != 2 or a[0] not in ("book", "evaluate") or not {"family", "procedure"} <= set(kw):
        sys.exit(__doc__)
    {"book": book, "evaluate": evaluate}[a[0]](Path(a[1]), kw["family"], json.loads(Path(kw["procedure"]).read_text()))
