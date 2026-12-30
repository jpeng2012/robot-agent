#!/usr/bin/env python3
"""SCALE001-M4-RC-R0 timeout diagnostic (policy-venv; CPU only; no simulator, no GPU, no model call).
Re-runs the FROZEN v3 provider, inside the unchanged M3 sandbox (bubblewrap + seccomp + import gate), on the exact
history.npz / obs.npz the runtime wrote for the V1 call that was killed (10379/0 arm C, invocation 2, step 644).
Run 1: the frozen 30 s cell limit (reproduction). Run 2: a diagnostic-only 180 s cell limit (true duration and the
decision v3 would have returned). Nothing is acted on; v3 is not modified.
  policy-venv/bin/python scale001_m4rc_timeout_diag.py <src_obs_dir> <out.json>"""
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_m3_runtime as RT  # noqa: E402

V3 = ROOT / "docs/scale001/m4a1/session/selected/restore_block_stack_v3_1efe54cf8c5d.py"
V3_SHA = "1efe54cf8c5d28b4256fc6f75da614c1917a33fd6dca5f555316695e1ba4d214"


def run(obs_dir, cell_s):
    sb = RT.open_sandbox([(V3.parent, "/cap"), (obs_dir, "/obs")], limits={"cell_timeout_s": cell_s})
    out = {"cell_timeout_s": cell_s}
    try:
        res, err, _, wall = RT._cell(sb, f"print({RT.SENT!r} + __import__('json').dumps(cap_load('/cap/{V3.name}')))")
        out["load"] = {"res": res, "err": err, "wall_s": round(wall, 3)}
        res, err, _, wall = RT._cell(sb, f"import json as _j; _h = load_npz('/obs/history.npz'); print({RT.SENT!r} + _j.dumps(cap_reset(str(_h['instruction']), '/obs/history.npz')))")
        out["reset"] = {"res": res, "err": (err or "")[-400:], "wall_s": round(wall, 3)}
        t = time.perf_counter()
        try:
            res, err, _, wall = RT._cell(sb, f"print({RT.SENT!r} + __import__('json').dumps(cap_step('/obs/obs.npz', 300)))")
            out["step"] = {"status": (res or {}).get("status"), "evidence": (res or {}).get("evidence"), "n_actions": None if not res or res.get("actions") is None else len(res["actions"]),
                           "compute_s": (res or {}).get("compute_s"), "wall_s": round(wall, 3), "err": (err or "")[-400:]}
        except RT.CS.SandboxError as e:
            out["step"] = {"killed": str(e)[-200:], "wall_s": round(time.perf_counter() - t, 3)}
    finally:
        try:
            sb.close()
        except Exception:  # noqa: BLE001
            pass
    return out


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    assert hashlib.sha256(V3.read_bytes()).hexdigest() == V3_SHA, "v3 hash mismatch"
    with tempfile.TemporaryDirectory() as td:
        for f in ("history.npz", "obs.npz"):
            shutil.copy(src / f, Path(td) / f)
        ins = {f: hashlib.sha256((src / f).read_bytes()).hexdigest() for f in ("history.npz", "obs.npz")}
        r = {"provider_sha256": V3_SHA, "inputs": str(src), "input_sha256": ins, "runs": [run(Path(td), 30.0), run(Path(td), 180.0)]}
    dst.write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps(r, default=str))
