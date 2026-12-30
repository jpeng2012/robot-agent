"""Runs m10_ts2_toolhost.continuation and its guards on CPU in the policy environment: the launch is replaced by copying an
already recorded run (from tests/m10_ts2_drive.py) into the runs folder and booking a ledger line; no simulator, no GPU.

  python m10_ts2_toolhost_drive.py <work_dir> <recorded_run_dir> <baseline.json> <items.json> <scenario>     prints one JSON line"""
import json
import os
import shutil
import sys
from pathlib import Path

W, RUN, BASE, ITEMS, SCENARIO = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
(W / "agent/continuation").mkdir(parents=True, exist_ok=True)
os.environ.update(M4_ACQ_EVIDENCE=str(W / "agent"), M4_ACQ_GPU_CAP_H="3.0", M10_TS2_LEDGER=str(W / "ledger.jsonl"), M10_TS2_STORAGE_GB="0.001" if SCENARIO == "storage" else "0.3")
if SCENARIO == "gpu":
    (W / "ledger.jsonl").write_text(json.dumps({"wall_s": 2.9 * 3600}) + "\n")            # 2.9 h used + the worst case of one launch > 3.0 h
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import m10_ts2_panel as P  # noqa: E402
import m10_ts2_toolhost as TH  # noqa: E402
import scale001_m4_simguard as SG  # noqa: E402

P.scoring_items = lambda: json.loads(ITEMS.read_text())["items"]          # amendment 1: the expanded scoring panel and matched baselines
P.XBASE, P.RUNS, P.XPREFIX = BASE, W / "runs", W / "prefix"
P.libraries = (lambda: (_ for _ in ()).throw(RuntimeError("driver query failed"))) if SCENARIO == "libs_error" else \
    (lambda: {"loaded_driver": "1", "generator_match": SCENARIO != "libs_mismatch", "simulator_match": True})
TH.TH4._disk_refusal = lambda: "disk guard: test" if SCENARIO == "disk" else None
SG.busy = lambda: "another simulator is running" if SCENARIO == "busy" else None
launches = []


def launch(label, plan, ledger, cap_s, kind):
    launches.append({"label": label, "n": len(plan), "budgets": sorted({p["budget_after_trigger"] for p in plan}), "programs": sorted({p["capability"] for p in plan}),
                     "stages": sorted({p["ts"]["stage"] for p in plan}), "cap_s": cap_s, "kind": kind})
    shutil.copytree(RUN, P.RUNS / label)
    with open(ledger, "a") as f:
        f.write(json.dumps({"label": label, "wall_s": 600.0, "kind": kind}) + "\n")
    return 600.0, 1 if SCENARIO == "rc1" else 0, {}


P.launch = launch
if SCENARIO == "leak":
    TH.SC.leak_refusals = lambda *a, **k: ["steps.jsonl: key 'qpos'"]
out = []
for k in range(5 if SCENARIO == "count" else 1):
    out.append(TH.continuation({"program": "/w/programs/v1.py", "label": f"ts2_score{k + 1}_v1"}))
exports = sorted(str(p.relative_to(W / "agent")) for p in (W / "agent/continuation").rglob("*") if p.is_file())
trusted = sorted(str(p.relative_to(W)) for p in (W / "runs").rglob("continuation_trusted.json")) if (W / "runs").exists() else []
TH.TH4.TH.OUT.write(json.dumps({"results": out, "launches": launches, "exports": exports, "trusted": trusted, "ops": sorted(TH.OPS), "used_h": TH.used_h()}, default=str) + "\n")   # the tool host's reply channel (stdout is redirected)
