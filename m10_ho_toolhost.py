"""SCALE001-M10 handover tool host: m10_e2e_toolhost (the M4 acquisition tool host unchanged, this experiment's GPU ledger, the
GPU libraries of the loaded driver, a stop at the GPU cap) with the handover scorer adapter (m10_ho_score.install) and its
trusted label log. Started by m10_ho.py in the policy environment, without any ANTHROPIC* variable. PREPARED, never run.

Stage 2 (turn 64) adds one op, run in the same process and under the same ledger:
  {"op": "continuation", "program": path, "label": str} -> one full-episode launch per call through m10_ho_cont (the Stage 1C
      path: recorded prefix to T, the program under the unchanged runtime and calling rule, pi0.5 after hand-back, T + 600
      steps, the task's own check), on the frozen continuation situations, paired with the frozen Stage 1C arm A records.
      The agent gets m10_ho_cont.agent_record per situation (no privileged field); the trusted records stay in the launch folder.
GPU: one allowance M4_ACQ_GPU_CAP_H for both kinds. A local score starts only if it leaves room for the continuation calls
not yet made; a continuation starts only if its worst case fits. Refusals before any simulation that say "GPU allowance" or
"disk guard" end the session's scoring (scale001_m4a1_coder.STOPS); since turn 67 (audit F1) a local refusal caused only by
the room kept for continuation scores says LOCAL_FULL instead, and the session goes on (continuation_score or submit)."""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_ho_calling as CR  # noqa: E402
import m10_ho_score as HS  # noqa: E402

HS.install()                                                    # before m10_e2e_toolhost keeps the port's __init__ and close
import m10_e2e_toolhost as ET  # noqa: E402
import scale001_m4r1_toolhost as TH4  # noqa: E402  (imported: its own loop does not run)

CAP_H = float(os.environ.get("M4_ACQ_GPU_CAP_H", "0"))
LOCAL_WORST_H = 0.5                                             # 15 items: prefix replays (3,276 steps over the 10 prefix items) plus the candidate and hold
CONT_MAX, CONT_S_PER_STEP, CONT_START_S = 2, 0.25, 300          # Stage 1C measured 0.235 GPU-s per step including start-up
CONT_ITEMS, CONT_PREFIX, CONT_BASE = (Path(os.environ.get(k, "/nonexistent")) for k in ("M10_HO_CONT_ITEMS", "M10_HO_CONT_PREFIX", "M10_HO_CONT_BASELINE"))
_done = []


def _used_h():
    import scale001_m4r1_driver as DRV
    return DRV.gpu_used_s() / 3600


def cont_items():
    return json.loads(CONT_ITEMS.read_text())["items"]


def cont_worst_h():
    import m10_ho_cont as C
    return (C.steps_bound(cont_items(), 1) * CONT_S_PER_STEP + CONT_START_S) / 3600


LOCAL_FULL = "local scoring allocation reached"                # turn 67 (audit F1): does not end the session (no STOPS phrase)


def local_score(m):
    """Three refusals before any simulation: the whole allowance cannot cover one more local score ("GPU allowance": the
    session ends; a continuation, at least as long, cannot start either); the local part is used up because the rest is kept
    for the continuation scores not yet made (LOCAL_FULL: the session goes on, with continuation_score or submit); the disk
    guard (TH4.score: the session ends)."""
    keep = (CONT_MAX - len(_done)) * cont_worst_h()
    if _used_h() + LOCAL_WORST_H > CAP_H:
        return {"result": None, "detail": f"GPU allowance for acquisition scoring reached ({_used_h():.2f} of {CAP_H} h used); no further scores"}
    if _used_h() + LOCAL_WORST_H + keep > CAP_H:
        return {"result": None, "detail": f"{LOCAL_FULL}: the remaining {CAP_H - _used_h():.2f} h of simulation are kept for the {CONT_MAX - len(_done)} continuation "
                                          f"scores not yet used ({keep:.2f} h); continuation_score and submit remain available"}
    return TH4.score(m["program"], m["label"])


def line(r):
    c = r["calls"]
    return (f"{r['outcome']}; policy alone: {r['baseline']}; pair: {r['paired']}; calls: {c.get('observation', 0)} declined, {CR.moved_text(c)}, {c.get('failed', 0)} failed before moving; "
            f"your steps {r['steps_under_program']}; policy steps after your last actions {r['policy_steps_after_handback']}; grippers open (left, right) at hand-back "
            f"{r['grippers_open_at_handback']}, at the end {r['grippers_open_at_end']}")


def continuation(m):
    import m10_ho_cont as C
    import scale001_m4_simguard as SG
    import scale001_m4r1_driver as DRV
    if len(_done) >= CONT_MAX:
        return {"result": None, "ran": False, "detail": f"the {CONT_MAX} continuation scores of this session are used"}
    try:
        why = (f"GPU allowance for continuation scoring reached ({_used_h():.2f} of {CAP_H} h used, {cont_worst_h():.2f} h needed)" if _used_h() + cont_worst_h() > CAP_H else None) \
            or TH4._disk_refusal() or SG.busy()
    except Exception as e:  # noqa: BLE001
        why = f"resource guard could not be evaluated ({type(e).__name__}: {e}); refusing (fail closed)"
    if why:
        return {"result": None, "ran": False, "detail": why}
    _done.append(m["label"])
    its, base = cont_items(), json.loads(CONT_BASE.read_text())
    wall, rc, cleanup = C.launch(m["label"], C.plans(its, "F", CONT_PREFIX, program=m["program"]), DRV.LEDGER, CAP_H * 3600, "continuation_score")
    d = Path(DRV.OUT) / m["label"]
    rec = C.outcomes(d, its) if rc == 0 else {}
    missing = sorted(i["opaque"] for i in its if i["opaque"] not in rec)
    trusted = {"label": m["label"], "program": m["program"], "wall_s": wall, "rc": rc, "cleanup": cleanup, "missing": missing,
               "records": {k: {x: y for x, y in v.items() if x != "executed"} for k, v in rec.items()},
               "paired": {k: C.paired(base[k], v) for k, v in rec.items()}, "interference": sorted(k for k, v in rec.items() if base[k]["success"] and not v["success"])}
    d.mkdir(parents=True, exist_ok=True)
    (d / "continuation_trusted.json").write_text(json.dumps(trusted, indent=1, default=str) + "\n")
    if rc != 0 or missing:
        return {"result": None, "ran": True, "detail": f"the continuation run did not finish (rc {rc}; {len(missing)} situations without a record)"}
    rows = {k: C.agent_record(rec[k], base[k]) for k in sorted(rec)}
    totals = {"situations": len(rows), **{p: sum(r["paired"] == p for r in rows.values()) for p in ("kept", "gained", "lost", "not_gained")},
              **{o: sum(r["outcome"] == o for r in rows.values()) for o in ("completed_by_program", "completed_after_handback", "completed_by_policy", "not_completed_within_budget")}}
    return {"result": {"items": {k: line(r) for k, r in rows.items()}, "totals": totals, "budget_steps_after_trigger": C.BUDGET}, "ran": True, "detail": ""}


OPS = {**TH4.OPS, "score": local_score, "continuation": continuation}

if __name__ == "__main__":
    assert not any(k.startswith("ANTHROPIC") for k in os.environ), "the tool host must not hold API credentials"
    P = HS.SCR.ScenePort
    P.__init__, P.close, P.__call__ = ET.started, ET.closed, HS.observed
    for msg in sys.stdin:                                       # scale001_m4r1_toolhost's loop, with OPS above
        m = json.loads(msg)
        t = time.time()
        try:
            r = OPS[m["op"]](m)
        except Exception as e:  # noqa: BLE001
            r = {"host_error": f"{type(e).__name__}: {e}"[-600:]}
        TH4.TH.OUT.write(json.dumps({**r, "host_s": round(time.time() - t, 2)}, default=str) + "\n")
