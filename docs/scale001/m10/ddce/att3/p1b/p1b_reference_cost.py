"""Resource assessment of the reference architecture (CPU only; existing records and the budget model; nothing is run
on the simulator). Writes p1b_reference_cost.json.

    python p1b_reference_cost.py

Measured inputs: the ten D09 diagnostic captures (steps, policy requests, episode and process seconds, the recorded
actions and digests), Q0 attempt 3's nine export jobs, F067's mean policy inference time for the adopted checkpoint.
Model inputs (unmeasured, named as such): p1b_budget's P1a-derived branch times and its assumed generated-decision
planning time; the reply size of one policy request (50 x 12 values assumed); the replay verification time."""
import glob
import gzip
import io
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "p1a", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import p1b_budget as BU  # noqa: E402

ROOT = HERE.parents[5]
CORE_BEFORE = {"expected": 6.36, "upper": 20.7}                         # P1B_Q0_ATT2_STOP_REPORT.md §9 (library recomputation, same-row predecessor)
VERIFY_S = {"expected": 0.5, "upper": 2.0}                              # assumed: one decision view (0.23 s planning measured) and the digests
REPLAYED_CORE_EPISODES = 15 * 4 + 15                                    # development rounds 1..4 and the final round's development cases
CORE_REFERENCES = 36                                                    # every refusal of the three panels is captured once


def main():
    steps, reqs, ep_s, proc_s, size = [], [], [], [], []
    for d in sorted(glob.glob(str(HERE / "d09_evidence" / "roundd09_*"))):
        sc = json.load(gzip.open(d + "/w00_DIAG.json.gz"))
        row = json.loads(open(d + "/w00_P1A.jsonl").readline())
        run = json.loads(open(d + "/RUN.json").read())
        steps.append(len(sc["steps"]["actions"]))
        reqs.append(len(sc["policy"]))
        ep_s.append(row["seconds"])
        proc_s.append(run["processes"][0]["seconds"])
        b = io.BytesIO()
        with gzip.open(b, "wt") as f:                                   # the reference's content at its real sizes; replies at the assumed 50 x 12
            json.dump({"actions": sc["steps"]["actions"], "digests": sc["steps"]["digests"], "records": row,
                       "channel": [{"exact": "0" * 64, "chunk": [[0.123456789012345 * (i + j + 1) for j in range(12)] for i in range(50)]} for _ in sc["policy"]]}, f)
        size.append(len(b.getvalue()))
    inf = json.loads((ROOT / "docs/v2_f067/summary.json").read_text())
    inf_s = next(v["B2"] for k, v in _walk(inf) if k == "mean_inference_s")
    att3 = json.loads((HERE / "q0_evidence/run3_export_stopped/roundq0e/RUN.json").read_text())
    exp_job = [p["seconds"] for p in att3["processes"]]
    b = BU.estimate(panel_independent=True)["basis"]
    saved = statistics.mean(reqs) * inf_s
    m = {"steps_per_episode": statistics.mean(steps), "policy_requests_per_episode": statistics.mean(reqs), "episode_s": statistics.mean(ep_s),
         "process_s": statistics.mean(proc_s), "process_startup_s": statistics.mean(proc_s) - statistics.mean(ep_s), "policy_inference_s_per_request": inf_s,
         "export_job_s": {"mean": statistics.mean(exp_job), "max": max(exp_job), "n": len(exp_job)},
         "reference_gz_bytes": {"mean": statistics.mean(size), "max": max(size), "assumption": "a reply of 50 x 12 values (the checkpoint's chunk; not measured)"}}
    # Q0 attempt 4. The execute round's episode IS the fresh-process replay: no episode is added. Per execution case:
    # startup, the replayed episode and its deferred diagnosis (P1a's per-refusal overhead, less the avoided inference),
    # the verification, then 3 repeats of C0 and the arms (planning for each proposing arm; execution of a fraction).
    def execute_case(kind):
        over = b["overhead_per_p1a_refusal_s"]["median" if kind == "expected" else "max"]
        plan = b["g_decision_planning_s_assumed"][kind]
        x = b["executed_branch_mean_s"] if kind == "expected" else b["executed_branch_max_s"]
        arms, frac = (4, b["executed_fraction"]) if kind == "expected" else (9, 1.0)   # proposing arms: K_HS, K_HX, its witness, Q0_POS / every non-negative arm
        return b["startup_s"] + over - (saved if kind == "expected" else 0.0) + VERIFY_S[kind] + 3 * (x * (1 + arms * frac) + arms * plan)
    q0 = {k: {"export_h": 15 * (m["export_job_s"]["mean" if k == "expected" else "max"] + 1.0) / 3600, "cpu_h": 0.0,
              "execute_h": 2 * execute_case(k) / 3600} for k in ("expected", "upper")}
    for k in q0:
        q0[k]["total_h"] = q0[k]["export_h"] + q0[k]["execute_h"]
    core = {k: {"before_h": CORE_BEFORE[k], "inference_avoided_h": -(REPLAYED_CORE_EPISODES * saved / 3600 if k == "expected" else 0.0),
                "verification_h": REPLAYED_CORE_EPISODES * VERIFY_S[k] / 3600} for k in ("expected", "upper")}
    for k in core:
        core[k]["with_references_h"] = core[k]["before_h"] + core[k]["inference_avoided_h"] + core[k]["verification_h"]
    out = {"measured": m,
           "replay": {"policy_inference_avoided_s_per_replayed_episode": saved, "share_of_episode": saved / m["episode_s"],
                      "added_episodes": 0, "startup_overhead_s": 0.0,
                      "startup_note": "a replaying worker starts as a capturing one (the policy server is still loaded: the arms after S need it)",
                      "verification_s_assumed": VERIFY_S},
           "storage": {"per_reference_bytes": m["reference_gz_bytes"]["max"], "q0_15_references_mb": 15 * max(size) / 1e6,
                       "core_references": CORE_REFERENCES, "core_mb": CORE_REFERENCES * max(size) / 1e6},
           "q0_attempt4_gpu_worker_hours": q0,
           "q0_note": ("upper = every maximum at once (P1a's largest refusal overhead and branch, 60 s planning assumed for each of 9 arms and 3 repeats); "
                       "the launcher's hard cap ends a round incomplete rather than exceed it"),
           "core_gpu_worker_hours": core, "core_replayed_episodes": REPLAYED_CORE_EPISODES,
           "core_cap_gpu_worker_hours": 9.0, "core_cap_note": "provisional, unchanged pending live qualification (the user's decision)",
           "unmeasured": ["generated-decision planning time on the live model", "executed generated-branch time", "replay verification time",
                          "the policy reply's size", "whether a replayed episode's wall time equals a captured one's less the inference"]}
    (HERE / "p1b_reference_cost.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"measured": m, "q0": q0, "core": core, "storage": out["storage"], "replay": out["replay"]}, indent=1, default=str))


def _walk(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from _walk(v)


if __name__ == "__main__":
    main()
