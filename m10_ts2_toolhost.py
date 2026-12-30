"""SCALE001-M10 turn_switch S2: tool host. Turn 81; CPU-tested only, never run with a simulator. Started by m10_ts2.ToolHost in
the policy environment, without any ANTHROPIC* variable. Protocol: docs/scale001/m10/turn_switch/s2/S2_PROTOCOL.md.

scale001_m4r1_toolhost (the M4 acquisition tool host, imported unchanged) for "bounds", "run_python" (/evidence = the S2
agent folder) and "check" (offline reset + first step on a case's own runtime inputs, no simulator). Its local "score" op is
NOT offered: S2 has no local scoring. One op added, after m10_ho_resume_toolhost.continuation:
  {"op": "continuation", "program": path, "label": str} -> one launch on the frozen 8-situation panel through m10_ts2_panel.launch
      (the existing driver, the S2 launcher, the m10ho calling limits under the m10ts/1 schedule), at most CONT_MAX per session.
      Guards before any simulation, each failing closed: count, GPU (used + worst case of one launch <= the session's cap),
      the disk guard, another simulator, the GPU libraries against the loaded driver. Trusted records stay in the launch folder
      (continuation_trusted.json); the agent gets m10_ts2_score.feedback and an export of its run's robot-observable files after a
      leak check (a failed check removes the export and says so).
Environment: M4_ACQ_EVIDENCE (agent folder), M4_ACQ_GPU_CAP_H (this session's scoring cap), M10_TS2_LEDGER (GPU ledger),
M10_TS2_STORAGE_GB (storage allowance). Amendment 1 (turn 83): the expanded scoring panel (m10_ts2_panel.scoring_items), pairs
against each situation's matched baseline (m10_ts2_score.totals_x), at most 3 scores, the storage guard."""
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_ts2_panel as P  # noqa: E402
import m10_ts2_score as SC  # noqa: E402
import scale001_m4r1_toolhost as TH4  # noqa: E402  (its own loop does not run)

CONT_MAX = 3                                                    # amendment 1: 3 scores of the expanded panel fit the unchanged 3.0 GPU-h cap
CAP_H = float(os.environ.get("M4_ACQ_GPU_CAP_H", "0"))
LEDGER = Path(os.environ.get("M10_TS2_LEDGER", "/nonexistent"))
STORAGE_CAP_GB = float(os.environ.get("M10_TS2_STORAGE_GB", "0"))  # amendment 1: the session's storage allowance, checked before each launch
_done = []


def used_h():
    return sum(json.loads(x)["wall_s"] for x in open(LEDGER)) / 3600 if LEDGER.exists() else 0.0


def worst_h():
    return P.worst_h(len(P.scoring_items()))


def worst_gb():
    return len(P.scoring_items()) * SC.EPISODE_STEPS * P.GB_PER_STEP_RUN * 1.1      # + 10 % for the agent's export


def used_gb():
    """Storage of this session's scoring launches and exports."""
    paths = [P.RUNS / x for x in _done] + [TH4.TH.EVIDENCE / "continuation"]
    return sum(f.stat().st_size for p in paths if p.exists() for f in p.rglob("*") if f.is_file()) / 1e9


def refusal():
    """Why a continuation may not start now (None: it may). Every guard fails closed."""
    import scale001_m4_simguard as SG
    if len(_done) >= CONT_MAX:
        return f"the {CONT_MAX} continuation scores of this session are used"
    try:
        if used_h() + worst_h() > CAP_H:
            return f"GPU allowance for continuation scoring reached ({used_h():.2f} of {CAP_H} h used, {worst_h():.2f} h needed)"
        if used_gb() + worst_gb() > STORAGE_CAP_GB:
            return f"disk guard: storage allowance for continuation scoring reached ({used_gb():.3f} of {STORAGE_CAP_GB} GB used, {worst_gb():.3f} GB needed)"
        lib = P.libraries()
        return (TH4._disk_refusal() or SG.busy() or
                (None if lib["generator_match"] and lib["simulator_match"] else f"GPU libraries do not match the loaded driver {lib['loaded_driver']}"))
    except Exception as e:  # noqa: BLE001
        return f"resource guard could not be evaluated ({type(e).__name__}: {e}); refusing (fail closed)"


def continuation(m):
    why = refusal()
    if why:
        return {"result": None, "ran": False, "detail": why}
    _done.append(m["label"])
    its, base = P.scoring_items(), json.loads(P.XBASE.read_text())["records"]
    wall, rc, cleanup = P.launch(m["label"], SC.plans(its, "F", P.XPREFIX, m["program"]), LEDGER, CAP_H * 3600, "continuation_score")
    d = P.RUNS / m["label"]
    rec = SC.outcomes(d, its) if rc == 0 else {}
    missing = sorted(i["opaque"] for i in its if i["opaque"] not in rec)
    trusted = {"label": m["label"], "program": m["program"], "wall_s": wall, "rc": rc, "cleanup": cleanup, "missing": missing, "records": rec}
    d.mkdir(parents=True, exist_ok=True)
    if rc != 0 or missing:
        (d / "continuation_trusted.json").write_text(json.dumps(trusted, indent=1, default=str) + "\n")
        return {"result": None, "ran": True, "detail": f"the continuation run did not finish (rc {rc}; {len(missing)} situations without a record)"}
    tot = SC.totals_x(rec, base, its)
    rows = {k: SC.agent_record_x(rec[k], base[k], tot["pairs"][k]) for k in sorted(rec)}
    fb = SC.feedback_x(rows, tot, m["label"])
    dest = TH4.TH.EVIDENCE / "continuation" / m["label"]
    try:
        n = SC.export(d, dest, rows, fb["outcomes"]["items"])
        leaks = SC.leak_refusals(dest, P.HIDDEN, root=TH4.TH.EVIDENCE)
    except Exception as e:  # noqa: BLE001
        n, leaks = 0, [f"export failed: {type(e).__name__}: {e}"[:300]]
    if leaks:
        shutil.rmtree(dest, ignore_errors=True)
        fb["outcomes"]["evidence"] = "not available for this run (the export did not pass its check; reported to the operator)"
    trusted.update(totals=tot, export={"dest": str(dest), "chars": n, "refusals": leaks, "kept": not leaks}, agent_feedback=fb)
    (d / "continuation_trusted.json").write_text(json.dumps(trusted, indent=1, default=str) + "\n")
    return {"result": fb, "ran": True, "detail": ""}


OPS = {k: TH4.OPS[k] for k in ("bounds", "run_python", "check")}
OPS["continuation"] = continuation

if __name__ == "__main__":
    assert not any(k.startswith("ANTHROPIC") for k in os.environ), "the tool host must not hold API credentials"
    for msg in sys.stdin:                                       # scale001_m4r1_toolhost's loop, with OPS above
        m = json.loads(msg)
        t = time.time()
        try:
            r = OPS[m["op"]](m) if m["op"] in OPS else {"host_error": f"op {m['op']!r} is not offered in S2"}
        except Exception as e:  # noqa: BLE001
            r = {"host_error": f"{type(e).__name__}: {e}"[-600:]}
        TH4.TH.OUT.write(json.dumps({**r, "host_s": round(time.time() - t, 2)}, default=str) + "\n")
