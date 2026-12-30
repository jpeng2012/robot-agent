#!/usr/bin/env python3
"""SCALE001-M4-RC-R1 readiness smoke test driver ($0 API; one simulator process; 0.5 GPU-h stage ceiling, own ledger).

  python3 scale001_m4rc_r1_driver.py plan     write docs/scale001/m4rc/r1/readiness_plan.json (frozen BEFORE the rollout)
  python3 scale001_m4rc_r1_driver.py run      one simulator process (run_m4rc.sh, the RC-R0 derived ownership client)
  python3 scale001_m4rc_r1_driver.py status

Cases are the RC-R0 diagnostic cases (acquisition side, scenes 10700-10749, policy seed 0, IN-SAMPLE for v3): recorded
frozen-pi0.5 actions are replayed up to the recorded runtime trigger, then the derived integration acts live. Arm C =
v3s with ownership 'restore_only'; arm D = frozen v3 with ownership 'continuation'. Not validation. The RC-R0 ledger and
its unused allocation are not touched (separate ledger out/m4r1/r1_gpu_ledger.jsonl, cap 1800 s). No fresh pool."""
import hashlib
import json
import os
import sys

R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, R)
import scale001_m4rc_driver as RC  # noqa: E402
import scale001_m4rc_v3s as BV  # noqa: E402
import scale001_m4_simguard as SG  # noqa: E402

DRV = RC.DRV
DRV.LEDGER, DRV.CAP_S = f"{RC.OUT}/r1_gpu_ledger.jsonl", 1800
DOCS = f"{R}/docs/scale001/m4rc/r1"
PLAN = f"{DOCS}/readiness_plan.json"
LABEL = "rc_r1_ready01"
V3S = f"{BV.DERIVED}/{json.load(open(BV.PROV))['file']}"
CASES = [(10705, 338, "C", "v3s: restore b2 (lost at 319); a later pi0.5-release reinvocation must ABSTAIN instead of placing b3 (rc_diag01 restore_only with v3 placed b3 at 765)"),
         (10720, 334, "C", "v3s: second restoration case (b2 lost at 320); same expectation (rc_diag01 v3 restore_only reinvoked at 680 and placed b3)"),
         (10700, 346, "C", "v3s at an intact-stack pi0.5-release trigger: abstention (no action) outside active recovery"),
         (10701, 830, "C", "v3s: late disruption (lost 740), perception-related abstentions in rc_diag01 with v3; legitimate second external initiation path; handoff"),
         (10705, 338, "D", "frozen v3 + one bounded continuation (matched rc_diag01 case: success at 589 there): ownership retained through the continuation; termination at task success")]
ARM_IMPL = {"C": ("restore_only", V3S), "D": ("continuation", RC.PROVIDER)}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def plan():
    if os.path.exists(PLAN):
        sys.exit(f"{PLAN} exists (frozen before the rollout)")
    prov = BV.verify()
    entries = [{"env_seed": s, "policy_seed": 0, "rollout": 1, "arm": "F", "capability": ARM_IMPL[arm][1], "ownership": ARM_IMPL[arm][0],
                "replay": {"steps": f"{RC.OUT}/{RC.BASE[s]}/steps.jsonl", "until": t}} for s, t, arm, _ in CASES]
    bound = len(CASES) * RC.EP_WORST_S + RC.START_S
    doc = {"id": "SCALE001-M4-RC-R1 readiness smoke plan (frozen before the rollout)", "date": "2026-12-05",
           "inputs": "RC-R0 diagnostic cases (acquisition side, M4-R1 readiness baseline traces, policy seed 0): IN-SAMPLE for v3 and v3s; diagnostic only, never validation",
           "implementations": {"v3": {"path": RC.PROVIDER, "sha256": RC.PROVIDER_SHA, "arms": ["D"]},
                               "v3s": {"path": V3S, "sha256": prov["sha256"], "provenance": os.path.relpath(BV.PROV, R), "arms": ["C"]}},
           "harness": {"client": "scale001_eval_recorder_m4rc.py (RC-R0 derived client, unchanged)", "launcher": "run_m4rc.sh (unchanged)", "recorder_arm": "F (runtime trigger) with plan keys 'capability' and 'ownership'"},
           "cases": [{"scene": s, "replay_until": t, "protocol_arm": arm, "implementation": "v3s" if arm == "C" else "v3", "ownership": ARM_IMPL[arm][0], "purpose": why} for s, t, arm, why in CASES],
           "plan_entries": entries,
           "checks_declared": {
               "C_restores": "10705 / 10720: the first v3s invocation restores b2 (offline b2_on_b1 false at start, true at end; provider end 'completed')",
               "C_abstains_not_top": "every v3s invocation that starts with b2 on b1 and b3 not on b2 returns 'abstain' with the contract reason and 0 actions; offline b3_on_b2 never becomes true during any v3s-held step (C strictness validity)",
               "C_reinvocation_allowed": "a later pi0.5 release may start a second external invocation (<= 2 per episode); no capability release starts one",
               "D_continuation": "10705 D: one internal continuation after 'completed', same step, no pi0.5 step between, <= 2 invocations; episode ends at task success while the capability holds control (episode_end)",
               "no_self_trigger": "0 external initiations from capability-executed releases (C and D)",
               "handoff": "after every recovery_closed with a handoff, the next executed action is a policy action",
               "intact_stack": "10700: no capability action at an intact-stack external trigger",
               "safety": "0 rejected chunks expected; commanded TCP z >= 0.745 m (validator); measured TCP and base displacement reported",
               "timeouts": "any provider timeout (30 s cell) ends fail-closed with a handoff and is classified as a provider program error (contract.md section 6); none expected",
               "v3_unchanged": "v3 sha256 verified before and after; v3s sha256 + provenance re-derived before the run",
               "process": "episodes end by the environment; container removed and no evaluator client left (verified), wall time booked"},
           "outcome_use": "per-case diagnostics only; no rate, no gate, no validation claim; nothing is re-run or modified on outcome",
           "budget": {"stage_gpu_h": 0.5, "this_process_bound_s": bound, "timeout_s": 1800}}
    os.makedirs(DOCS, exist_ok=True)
    json.dump(doc, open(PLAN, "w"), indent=1)
    print(json.dumps({"cases": doc["cases"], "budget": doc["budget"]}, indent=1))


def run():
    assert sha(RC.PROVIDER) == RC.PROVIDER_SHA, "v3 hash"
    assert sha(RC.FROZEN_RECORDER[0]).startswith(RC.FROZEN_RECORDER[1]), "frozen recorder changed"
    doc = json.load(open(PLAN))
    assert sha(V3S) == doc["implementations"]["v3s"]["sha256"] == BV.verify()["sha256"], "v3s hash / provenance"
    wall, rc, cl = RC.run_process(LABEL, doc["plan_entries"], doc["budget"]["timeout_s"], "rc_r1_readiness")
    assert sha(RC.PROVIDER) == RC.PROVIDER_SHA, "v3 hash after run"
    res = {"label": LABEL, "wall_s": wall, "exit": rc, "cleanup": cl, "gpu_h_stage": round(DRV.gpu_used_s() / 3600, 3),
           "v3_sha_after": sha(RC.PROVIDER), "v3s_sha_after": sha(V3S)}
    json.dump(res, open(f"{DOCS}/readiness_run.json", "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "plan":
        plan()
    elif cmd == "run":
        run()
    elif cmd == "status":
        print(json.dumps({"gpu_h_stage": round(DRV.gpu_used_s() / 3600, 3), "cap_h": DRV.CAP_S / 3600, "busy": SG.busy(), "footprint_gb": round(DRV.footprint_gb(), 2)}))
    else:
        sys.exit(__doc__)
