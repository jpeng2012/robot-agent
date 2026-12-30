"""Runs m10_mw2_toolhost (the microwave arm's tool host) on CPU in the policy environment: adapt(), then continuation with the
launch replaced by copying an already recorded run (tests/m10_ts2_drive.py) and booking a ledger line. No simulator, no GPU.

  python m10_mw2_toolhost_drive.py <work_dir> <recorded_run_dir> <baseline.json> <items.json> <scenario>     prints one JSON line
  scenarios: ok | claimed (another process holds the scoring-host claim) | refused (the launch adapter refuses) |
             gpu (turns 105, 106: the GPU admission arithmetic for a 12-situation panel at 12,060 s, then a score asked after two launches of 4,260 s)"""
import json
import os
import shutil
import sys
from pathlib import Path

W, RUN, BASE, ITEMS, SCENARIO = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
(W / "agent/continuation").mkdir(parents=True, exist_ok=True)
os.environ.update(M4_ACQ_EVIDENCE=str(W / "agent"), M4_ACQ_GPU_CAP_H="3.35", M10_TS2_LEDGER=str(W / "ledger.jsonl"), M10_TS2_STORAGE_GB="0.35", M10_MW2_ARM="B",
                  M10_MW2_ACCESS_LOG=str(W / "access.jsonl"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import m10_mw2_panel as MP  # noqa: E402
import m10_mw2_toolhost as TH  # noqa: E402
import scale001_m4_simguard as SG  # noqa: E402

before = {"task": MP.TS.TASK, "claim": TH.CLAIM.name}
MP.BASE, MP.ITEMS, MP.PREFIX = BASE, ITEMS, W / "prefix"
MP.E.libraries = lambda: {"loaded_driver": "1", "generator_match": True, "simulator_match": True}
TH.adapt()
TH.P.RUNS = W / "runs"
TH.T2H.TH4._disk_refusal = lambda: None
SG.busy = lambda: None
launches = []


def launch(label, plan, ledger, cap_s, kind, claim):
    launches.append({"label": label, "n": len(plan), "programs": sorted({p["capability"] for p in plan}), "stages": sorted({p["ts"]["stage"] for p in plan}), "cap_s": cap_s,
                     "kind": kind, "claim": Path(claim).name, "claim_pid_is_mine": json.loads(Path(claim).read_text())["pid"] == os.getpid(),
                     "situations": [p["situation"] for p in plan], "prefix": sorted({str(Path(p["replay"]["steps"]).parent) for p in plan})})
    if SCENARIO == "refused":
        return 0.0, None, {"refused": "another simulator is running"}
    shutil.copytree(RUN, TH.P.RUNS / label)
    with open(ledger, "a") as f:
        f.write(json.dumps({"label": label, "wall_s": 600.0, "kind": kind}) + "\n")
    return 600.0, 0, {}


MP.launch = launch
gpu = {}
if SCENARIO == "gpu":
    import m10_ts3_launch as LA
    TH.P.scoring_items = lambda: [None] * 12
    ledger, cap_s = W / "ledger.jsonl", TH.T2H.CAP_H * 3600
    for name, walls in (("nothing used", []), ("one worst case", [3900]), ("two expected", [2878, 2878]), ("two worst cases", [3900, 3900]), ("edge, one second over", [3900, 3901]),
                        ("two worst cases, each with a full teardown booked", [4260, 4260])):
        ledger.write_text("".join(json.dumps({"label": f"x{i}", "wall_s": float(w), "kind": "continuation_score"}) + "\n" for i, w in enumerate(walls)))
        gpu[name] = {"used_s": sum(walls), "worst_s": MP.worst_s(12), "cap_s": cap_s, "audited_rule_admits": TH.T2H.used_h() + TH.T2H.worst_h() <= TH.T2H.CAP_H,
                     "launch_timeout_s": min(LA.DRIVER_CLIENT_TIMEOUT_S, cap_s - sum(walls) - LA.TEARDOWN_RESERVE_S), "admission": TH.gpu_admission()}
    gpu["constants"] = {"teardown_reserve_s": LA.TEARDOWN_RESERVE_S, "timeout_max_s": LA.DRIVER_CLIENT_TIMEOUT_S, "start_s": TH.P.START_S}
if SCENARIO == "claimed":
    TH.CLAIM.write_text(json.dumps({"pid": 1, "t": 0}) + "\n")
out = [TH.OPS["continuation"]({"program": "/w/programs/v1.py", "label": "mw2B_score1_v1"})]
exports = sorted(str(p.relative_to(W / "agent")) for p in (W / "agent/continuation").rglob("*") if p.is_file())
trusted = sorted(str(p.relative_to(W)) for p in (W / "runs").rglob("continuation_trusted.json")) if (W / "runs").exists() else []
TH.TH.OUT.write(json.dumps({"results": out, "launches": launches, "exports": exports, "trusted": trusted, "ops": sorted(TH.OPS), "used_h": TH.T2H.used_h(), "before": before,
                            "task_in_host": MP.TS.TASK, "leak_words_are_this_tasks": TH.SC.LEAK_WORDS == MP.LEAK_WORDS, "hidden": sorted(TH.P.HIDDEN)[:2],
                            "hook_in_prelude": TH.HOOK in TH.TH.PRELUDE, "gpu": gpu}, default=str) + "\n")
