"""SCALE001-M10 external skill reuse, stage E2: tool host of one arm's acquisition session. Turn 101; CPU-tested only, never run
with a simulator. Started by m10_mw2.ToolHost in the policy environment, without any ANTHROPIC* variable.
Protocol: docs/scale001/m10/external_skills/e1/E1_E2_PROTOCOL.md.

m10_ts2_toolhost, imported unchanged, with this task's panel in place of turn_switch's (attributes set in this process only):
  bounds, check      unchanged
  continuation       unchanged code; it reads the microwave scoring panel, matched baselines and prefix files (m10_mw2_panel) and
                     launches through m10_mw2_panel.launch under a claim this process creates (one scoring host per arm, once)
  run_python         unchanged, then one trusted cell that collects which /evidence files the agent's cell opened
EVIDENCE FILE-ACCESS LOG (trusted side, outside the agent folder; M10_MW2_ACCESS_LOG): one line per run_python call with its
number, wall time, the sha256 of the submitted code and the /evidence paths opened, in order. The paths come from a Python
audit hook installed in the analysis sandbox by the prelude; it sees every open() made by Python code in that process. It does
not see files read by native code (cv2.imread), paths given as bytes, or paths that do not begin with /evidence as written
(a relative path), and code inside the sandbox could tamper with it, so it is a record, not a security boundary; the provenance analysis also extracts the paths written in the journaled code and reports disagreements.
Environment: M10_MW2_ARM (A or B), M10_MW2_ACCESS_LOG, and m10_ts2_toolhost's M4_ACQ_EVIDENCE, M4_ACQ_GPU_CAP_H, M10_TS2_LEDGER,
M10_TS2_STORAGE_GB."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_mw2_panel as MP  # noqa: E402
import m10_ts2_toolhost as T2H  # noqa: E402  (its own loop does not run)

P, SC, TH = T2H.P, T2H.SC, T2H.TH4.TH
ARM = os.environ.get("M10_MW2_ARM", "")
ACCESS_LOG = Path(os.environ.get("M10_MW2_ACCESS_LOG", "/nonexistent"))
CLAIM = Path(os.environ.get("M10_TS2_LEDGER", "/nonexistent")).with_name(f"scoring_host_{ARM}.claim")
HOOK = """
import warnings as _acc_w, json as _acc_json
def _acc_make():
    seen = []
    def hook(event, args):
        if event == "open" and args and isinstance(args[0], str) and args[0].startswith("/evidence"):
            seen.append(args[0])
    def take():
        out = list(seen)
        del seen[:]
        return _acc_json.dumps(out)
    _acc_w.sys.addaudithook(hook)
    return take
_acc_take = _acc_make()
del _acc_make
"""
_n = [0]


def adapt():
    """This process serves one microwave arm: the audited S2 host's panel accessors are pointed at m10_mw2_panel. No file is edited."""
    MP.TS.TASK, SC.LEAK_WORDS = MP.TASK, MP.LEAK_WORDS
    P.scoring_items, P.XBASE, P.XPREFIX, P.HIDDEN, P.libraries = MP.scoring_items, MP.BASE, MP.PREFIX, MP.HIDDEN, MP.E.libraries
    P.launch = lambda label, plan, ledger, cap_s, kind: MP.launch(label, plan, ledger, cap_s, kind, CLAIM)
    if HOOK not in TH.PRELUDE:
        TH.PRELUDE = TH.PRELUDE + HOOK


def claim():
    """The scoring host's run-once claim (m10_ts3_launch.claim): created by this process before its first launch."""
    import m10_ts3_launch as LA
    return CLAIM.exists() and json.loads(CLAIM.read_text()).get("pid") == os.getpid() or LA.claim(CLAIM)


def gpu_admission():
    """Turn 105. Why a score may not start for GPU time (None: it may), by the arithmetic m10_mw2_panel.launch itself uses for
    the process timeout: timeout = min(driver timeout, cap - used - teardown reserve). The audited guard admits on
    used + worst <= cap, where worst (start-up + episodes) holds no teardown; that could admit a score whose timeout is below
    the worst case. A score starts only when its launch can be given the worst case. Fails closed.
    Turn 106 (cap 12,060 s per arm): the 360 s reserve is taken once per admission, for the launch about to start (its teardown
    after a timeout kill). Earlier launches' teardown is not reserved again: the ledger books each launch from process start to
    the end of its cleanup, so it is already inside `used`. A third score therefore starts when the first two booked at most
    7,800 s together, their own teardown included."""
    import m10_ts3_launch as LA
    try:
        cap_s, worst = round(T2H.CAP_H * 3600, 3), MP.worst_s(len(P.scoring_items()))
        used = sum(json.loads(x)["wall_s"] for x in open(T2H.LEDGER)) if T2H.LEDGER.exists() else 0.0
        timeout = min(LA.DRIVER_CLIENT_TIMEOUT_S, cap_s - used - LA.TEARDOWN_RESERVE_S)
    except Exception as e:  # noqa: BLE001
        return f"GPU admission could not be evaluated ({type(e).__name__}: {e}); refusing (fail closed)"
    return None if timeout >= worst else (f"GPU allowance for continuation scoring reached: the launch could be given {max(timeout, 0):.0f} s "
                                          f"({cap_s:.0f} cap - {used:.0f} used - {LA.TEARDOWN_RESERVE_S} teardown reserve) and a score may need {worst:.0f} s")


def continuation(m):
    if not claim():
        return {"result": None, "ran": False, "detail": "this arm's scoring host has already been claimed by another process; no score"}
    why = gpu_admission()
    if why:
        return {"result": None, "ran": False, "detail": why}
    return T2H.continuation(m)


def opened():
    """The /evidence paths opened since the last call, from the sandbox's audit hook; None with a reason when they cannot be read."""
    sb = TH._an["sb"]
    if sb is None:
        return None, "the sandbox session ended; the accesses of this cell are not known"
    try:
        r = sb.run_cell("print(_acc_take())")
        return json.loads((r["stdout"] or "").strip().splitlines()[-1]), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"[:200]


def run_python(m):
    t = time.time()
    r = TH.run_python(m["code"])
    paths, why = opened()
    _n[0] += 1
    row = {"n": _n[0], "t_wall": round(t, 3), "arm": ARM, "code_sha256": hashlib.sha256(m["code"].encode()).hexdigest(), "is_error": bool(r.get("is_error")),
           "opened": paths, **({"not_logged": why} if why else {})}
    with open(ACCESS_LOG, "a") as f:
        f.write(json.dumps(row) + "\n")
    return r


OPS = {**T2H.OPS, "run_python": run_python, "continuation": continuation}

if __name__ == "__main__":
    assert not any(k.startswith("ANTHROPIC") for k in os.environ), "the tool host must not hold API credentials"
    assert ARM in ("A", "B"), "M10_MW2_ARM must be A or B"
    adapt()
    for msg in sys.stdin:                                       # m10_ts2_toolhost's loop, with OPS above
        m = json.loads(msg)
        t = time.time()
        try:
            r = OPS[m["op"]](m) if m["op"] in OPS else {"host_error": f"op {m['op']!r} is not offered"}
        except Exception as e:  # noqa: BLE001
            r = {"host_error": f"{type(e).__name__}: {e}"[-600:]}
        TH.OUT.write(json.dumps({**r, "host_s": round(time.time() - t, 2)}, default=str) + "\n")
