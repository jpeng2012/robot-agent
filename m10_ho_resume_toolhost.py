"""SCALE001-M10 handover, resumed acquisition m10ho_resume1: tool host. IMPLEMENTED 2026-12-12 (turn 72), never run with a
simulator. Started by m10_ho_resume.ToolHost in the policy environment, without any ANTHROPIC* variable.

m10_ho_toolhost, imported and unchanged (the M4 tool host, this experiment's GPU ledger, the handover scorer adapter, the local
score op and its LOCAL_FULL rule), with one setting and one op replaced:
  CONT_MAX            4 (version 1 and at most 3 agent versions); m10_ho_toolhost.local_score keeps room for the ones not made
  "continuation"      the Stage 2 op's launch path unchanged (m10_ho_cont.plans / launch / outcomes / agent_record / paired, the
                      same guards before any simulation), on the 15-situation panel (m10_ho_resume_panel) instead of the 10
                      frozen situations, plus: the pair rule per set (PAIR_RULE), totals per set, and an export of the
                      robot-observable files of the run to the agent's /evidence/continuation/<label>/ after a leak check
                      (fail closed: a failed check removes the export and says so).
The panel, prefix folder and baseline come from M10_HO_CONT_ITEMS, M10_HO_CONT_PREFIX, M10_HO_CONT_BASELINE (as in Stage 2);
the set-B prefix traces of the baseline from M10_HO_RES_TRACES; the agent folder is M4_ACQ_EVIDENCE."""
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_ho_resume_panel as RP  # noqa: E402
import m10_ho_toolhost as HT  # noqa: E402  (installs the scorer adapter; its own loop does not run)

CONT_MAX = 4
HT.CONT_MAX = CONT_MAX                                          # read by m10_ho_toolhost.local_score at call time
TRACES = Path(os.environ.get("M10_HO_RES_TRACES", "/nonexistent"))


def panel():
    return json.loads(HT.CONT_ITEMS.read_text())


def continuation(m):
    import m10_ho_cont as C
    import scale001_m4_simguard as SG
    import scale001_m4r1_driver as DRV
    if len(HT._done) >= CONT_MAX:
        return {"result": None, "ran": False, "detail": f"the {CONT_MAX} continuation scores of this session are used"}
    try:                                                        # = m10_ho_toolhost.continuation's guards, on the panel
        why = (f"GPU allowance for continuation scoring reached ({HT._used_h():.2f} of {HT.CAP_H} h used, {HT.cont_worst_h():.2f} h needed)"
               if HT._used_h() + HT.cont_worst_h() > HT.CAP_H else None) or HT.TH4._disk_refusal() or SG.busy()
    except Exception as e:  # noqa: BLE001
        why = f"resource guard could not be evaluated ({type(e).__name__}: {e}); refusing (fail closed)"
    if why:
        return {"result": None, "ran": False, "detail": why}
    HT._done.append(m["label"])
    p, base = panel(), json.loads(HT.CONT_BASE.read_text())
    its, sets = p["items"], p["sets"]
    wall, rc, cleanup = C.launch(m["label"], C.plans(its, "F", HT.CONT_PREFIX, program=m["program"]), DRV.LEDGER, HT.CAP_H * 3600, "continuation_score")
    d = Path(DRV.OUT) / m["label"]
    rec = C.outcomes(d, its) if rc == 0 else {}
    missing = sorted(i["opaque"] for i in its if i["opaque"] not in rec)
    traces_c = {k: RP.prefix_trace(d, k) for k in sets["B"] if k in rec}
    comp = RP.comparable(sets, rec, json.loads(TRACES.read_text()) if TRACES.exists() else {}, traces_c)
    trusted = {"label": m["label"], "program": m["program"], "wall_s": wall, "rc": rc, "cleanup": cleanup, "missing": missing, "sets": sets, "pair_rule": RP.PAIR_RULE,
               "records": {k: {x: y for x, y in v.items() if x != "executed"} for k, v in rec.items()}, "comparable": comp,
               "paired": {k: C.paired(base[k], v) for k, v in rec.items()}, "interference": sorted(k for k, v in rec.items() if base[k]["success"] and not v["success"] and comp[k]["comparable"])}
    d.mkdir(parents=True, exist_ok=True)
    if rc != 0 or missing:
        (d / "continuation_trusted.json").write_text(json.dumps(trusted, indent=1, default=str) + "\n")
        return {"result": None, "ran": True, "detail": f"the continuation run did not finish (rc {rc}; {len(missing)} situations without a record)"}
    rows = {k: C.agent_record(rec[k], base[k]) for k in sorted(rec)}
    fb, totals = RP.feedback(rows, sets, comp, m["label"])
    dest = HT.TH4.TH.EVIDENCE / "continuation" / m["label"]
    hidden = {int(i["seed"]) for i in its}
    try:
        n = RP.export(d, sets, dest, rows, fb["outcomes"]["items"])
        leaks = RP.leak_refusals(dest, hidden)
    except Exception as e:  # noqa: BLE001
        n, leaks = 0, [f"export failed: {type(e).__name__}: {e}"[:300]]
    if leaks:
        shutil.rmtree(dest, ignore_errors=True)
        fb["outcomes"]["evidence"] = "not available for this run (the export did not pass its check; reported to the operator)"
    trusted.update(totals=totals, export={"dest": str(dest), "chars": n, "refusals": leaks, "kept": not leaks}, agent_feedback=fb)
    (d / "continuation_trusted.json").write_text(json.dumps(trusted, indent=1, default=str) + "\n")
    return {"result": fb, "ran": True, "detail": ""}


OPS = {**HT.OPS, "continuation": continuation}

if __name__ == "__main__":
    assert not any(k.startswith("ANTHROPIC") for k in os.environ), "the tool host must not hold API credentials"
    P = HT.HS.SCR.ScenePort
    P.__init__, P.close, P.__call__ = HT.ET.started, HT.ET.closed, HT.HS.observed
    for msg in sys.stdin:                                       # m10_ho_toolhost's loop, with OPS above
        m = json.loads(msg)
        t = time.time()
        try:
            r = OPS[m["op"]](m)
        except Exception as e:  # noqa: BLE001
            r = {"host_error": f"{type(e).__name__}: {e}"[-600:]}
        HT.TH4.TH.OUT.write(json.dumps({**r, "host_s": round(time.time() - t, 2)}, default=str) + "\n")
