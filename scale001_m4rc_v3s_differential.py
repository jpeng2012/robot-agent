#!/usr/bin/env python3
"""SCALE001-M4-RC-R1 offline differential test of v3s against frozen v3 (policy-venv; CPU; no simulator, no GPU, no model).

Inputs: every stored (history.npz, obs.npz) pair the M3 runtime wrote for a stack_blocks_three provider call under
out/m4r1 (A1 acquisition scorer items, M4-V1 episodes, RC-R0 rc_diag01). The runtime overwrites obs.npz on every query,
so a pair is (history at invocation start, LAST observation of that invocation): a real recorded input, not necessarily
the original first-call input. Both providers run on each pair as a FRESH invocation (load, reset, one step) inside the
unchanged M3 sandbox with the frozen 30 s cell limit. Inputs are read-only binds; nothing is acted on.

Rule (v3 and v3s share analyse(), so v3s's ablation abstention identifies exactly the inputs on which v3 enters the
top-block branch): if v3s returns the ablation abstention, it must be 'abstain' with no actions (v3's result is
reported); otherwise status, evidence and the action chunk must be identical.
  policy-venv/bin/python scale001_m4rc_v3s_differential.py <out.json>"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_m3_runtime as RT  # noqa: E402
import scale001_m4rc_v3s as BV  # noqa: E402

OUT = Path("/home/user/workspace/robot_policy/external/scale001/out/m4r1")
SOURCES = ["scorer/*/cap/*/obs", "v1_b0*/cap/*/obs", "rc_diag01/cap/*/obs"]
ABL = "top-block placement outside the restoration-only contract"


def h(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def one(sb, cap, instr):
    out = {}
    res, err, _, _ = RT._cell(sb, f"print({RT.SENT!r} + __import__('json').dumps(cap_load('/cap/{cap}')))")
    if res != "loaded":
        return {"load_error": (err or "")[-200:]}
    res, err, _, _ = RT._cell(sb, f"print({RT.SENT!r} + __import__('json').dumps(cap_reset({instr!r}, '/obs/history.npz')))")
    if res is None:
        return {"reset_error": (err or "")[-200:]}
    try:
        res, err, _, wall = RT._cell(sb, f"print({RT.SENT!r} + __import__('json').dumps(cap_step('/obs/obs.npz', 300)))")
    except RT.CS.SandboxError as e:
        return {"killed": str(e)[-120:]}
    if res is None:
        return {"step_error": (err or "")[-200:]}
    a = res.get("actions")
    out.update(status=res.get("status"), evidence=res.get("evidence"), n_actions=None if a is None else len(a),
               actions_sha=None if a is None else hashlib.sha256(json.dumps(a).encode()).hexdigest()[:16], compute_s=res.get("compute_s"))
    return out


def main(dst):
    prov = BV.verify()
    v3, v3s = Path(BV.V3), Path(BV.DERIVED) / prov["file"]
    pairs = sorted(d for g in SOURCES for d in OUT.glob(g) if (d / "history.npz").exists() and (d / "obs.npz").exists())
    rows = []
    for i, d in enumerate(pairs):
        instr = str(RT.np.load(d / "history.npz", allow_pickle=False)["instruction"]) if "instruction" in RT.np.load(d / "history.npz").files else ""
        row = {"pair": str(d.relative_to(OUT)), "history_sha": h(d / "history.npz")[:16], "obs_sha": h(d / "obs.npz")[:16]}
        for name, p in (("v3", v3), ("v3s", v3s)):
            sb = RT.open_sandbox([(p.parent, "/cap"), (d, "/obs")])
            try:
                row[name] = one(sb, p.name, instr)
            finally:
                try:
                    sb.close()
                except Exception:  # noqa: BLE001
                    pass
        a, b = row["v3"], row["v3s"]
        ablated = ABL in str(b.get("evidence"))
        keys = ("status", "evidence", "n_actions", "actions_sha", "killed", "step_error", "load_error", "reset_error")
        row["v3_top_branch"] = ablated
        row["ok"] = (b.get("status") == "abstain" and b.get("n_actions") is None) if ablated else all(a.get(k) == b.get(k) for k in keys)
        rows.append(row)
        print(i + 1, len(pairs), row["pair"][-48:], a.get("status"), "|", b.get("status"), "top" if ablated else "", "OK" if row["ok"] else "MISMATCH", flush=True)
    top = [r for r in rows if r["v3_top_branch"]]
    res = {"id": "SCALE001-M4-RC-R1 v3 vs v3s offline differential test", "v3_sha256": BV.V3_SHA, "v3s_sha256": prov["sha256"],
           "inputs": SOURCES, "n_pairs": len(rows), "all_ok": all(r["ok"] for r in rows),
           "n_identical_outside_top_branch": sum(r["ok"] for r in rows if not r["v3_top_branch"]), "n_outside_top_branch": len(rows) - len(top),
           "n_top_branch": len(top), "v3_status_in_top_branch": {s: sum(1 for r in top if r["v3"].get("status") == s) for s in {r["v3"].get("status") for r in top}},
           "v3_killed": sum(1 for r in rows if "killed" in r["v3"]), "v3s_killed": sum(1 for r in rows if "killed" in r["v3s"]),
           "note": "pairs are (invocation-start history, last observation of that invocation); each is run as a fresh invocation; equivalence evidence only, no outcome",
           "rows": rows}
    Path(dst).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
