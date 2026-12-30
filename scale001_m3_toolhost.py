#!/usr/bin/env python3
"""SCALE001-M3-B tool host (policy-venv; started by scale001_m3_coder.py WITHOUT any ANTHROPIC* variable). Executes the
coding agent's tools so that the process holding the API key never hosts a sandbox or imports simulator-side code.
JSON lines on stdin -> one JSON line per request on the original stdout (library prints go to stderr):

  {"op": "run_python", "code": str}                         -> {"text": str, "images": [b64 png], "is_error": bool}
  {"op": "check", "program": path, "case": id, "work": dir} -> {"result": {...}}
  {"op": "test", "program": path, "cases": [id], "label": str, "stop_after": int} -> {"result": acq_result | None, "detail": str}"""
import base64
import json
import os
import shutil
import sys
import time
from pathlib import Path

OUT = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import scale001_m3_acq as ACQ  # noqa: E402
import scale001_m3_runtime as RT  # noqa: E402

EVIDENCE = RT.EXT / "out/m3/evidence"
CASES = ROOT / "docs/scale001/m3/acq_cases.json"
PRELUDE = """
import numpy as _np, cv2 as _cv2
_IMGS = []
def show(img):
    a = _np.asarray(img)
    if a.dtype != _np.uint8:
        a = _np.clip(a, 0, 255).astype(_np.uint8)
    if a.ndim == 2:
        a = _np.stack([a] * 3, -1)
    h, w = a.shape[:2]
    s = min(1.0, 640 / w, 480 / h)
    if s < 1:
        a = _cv2.resize(a, (int(w * s), int(h * s)), interpolation=_cv2.INTER_AREA)
    if len(_IMGS) < 4:
        _IMGS.append(_cv2.imencode('.jpg', _cv2.cvtColor(a, _cv2.COLOR_RGB2BGR), [int(_cv2.IMWRITE_JPEG_QUALITY), 90])[1].tobytes())
    print('[image %d shown]' % len(_IMGS))
"""
CHUNK = 2900                                                        # raw bytes per cell: the hex fits the child's 6000-character stdout cap


def _fetch_images(sb):
    """Images stored by show() in this cell, fetched in chunks (code_sandbox limits one protocol line to 64 KiB)."""
    r = sb.run_cell("print(_json_sizes())")
    sizes = json.loads(r["stdout"].strip().splitlines()[-1])
    out = []
    for i, n in enumerate(sizes):
        parts = []
        for a in range(0, n, CHUNK):
            parts.append(bytes.fromhex(sb.run_cell(f"print(_IMGS[{i}][{a}:{a + CHUNK}].hex())")["stdout"].strip()))
        out.append(base64.b64encode(b"".join(parts)).decode())
    sb.run_cell("_IMGS.clear()")
    return out


_an = {"sb": None}
CELL_S = float(os.environ.get("M3_CELL_S", "120"))


def run_python(code):
    if _an["sb"] is None:
        _an["sb"] = RT.open_sandbox([(EVIDENCE, "/evidence")], limits={"cell_timeout_s": CELL_S, "cpu_s": 3 * 3600})
        r = _an["sb"].run_cell(PRELUDE + "\ndef _json_sizes():\n    return '[' + ','.join(str(len(b)) for b in _IMGS) + ']'\n")
        if r["error"]:
            raise RuntimeError("analysis prelude failed: " + r["error"][-300:])
    try:
        r = _an["sb"].run_cell(code)
    except RT.CS.SandboxError as e:
        _an["sb"] = None
        return {"text": f"The sandbox session ended ({e}); a new one starts on the next call and earlier variables are gone.", "images": [], "is_error": True}
    try:
        imgs = _fetch_images(_an["sb"])
    except RT.CS.SandboxError as e:
        _an["sb"] = None
        return {"text": f"The sandbox session ended while returning images ({e}); a new one starts on the next call.", "images": [], "is_error": True}
    text = ((r["stdout"] or "") + (("\n" + r["error"]) if r["error"] else ""))[-8000:] or "(no output)"
    return {"text": text, "images": imgs, "is_error": bool(r["error"])}


def check(program, case, work):
    """reset(history) + the first step(trigger observation) in the capability sandbox, the chunk validated as at run time."""
    prog, d, work = Path(program), EVIDENCE / case, Path(work)
    h = dict(np.load(d / "history.npz", allow_pickle=False))
    run = RT.CapabilityRunner(prog, work, [float(x) for x in h["robot/base_pose"]])
    try:
        shutil.copy(d / "history.npz", work / "obs" / "history.npz")
        shutil.copy(d / "trigger_obs.npz", work / "obs" / "obs.npz")
        run._open()
        res, err, prints, wall = RT._cell(run.sb, f"print({RT.SENT!r} + __import__('json').dumps(cap_load('/cap/{prog.name}')))")
        if err:
            return {"stage": "load", "error": err[-1500:], "prints": prints}
        res, err, prints, wall = RT._cell(run.sb, f"print({RT.SENT!r} + __import__('json').dumps(cap_reset({str(h.get('instruction', ''))!r}, '/obs/history.npz')))")
        if err:
            return {"stage": "reset", "error": err[-1500:], "prints": prints, "reset_wall_s": round(wall, 2)}
        o = dict(np.load(d / "trigger_obs.npz", allow_pickle=False))
        res, err, prints2, wall2 = RT._cell(run.sb, f"print({RT.SENT!r} + __import__('json').dumps(cap_step('/obs/obs.npz', {RT.BOUNDS['invocation_steps']})))")
        if err or not isinstance(res, dict):
            return {"stage": "step", "error": (err or "no decision")[-1500:], "prints": (prints + prints2)[-1500:], "reset_wall_s": round(wall, 2), "step_wall_s": round(wall2, 2)}
        out = {"stage": "done", "status": res.get("status"), "evidence": str(res.get("evidence"))[:500], "n_actions": None if res.get("actions") is None else len(res["actions"]),
               "reset_wall_s": round(wall, 2), "step_wall_s": round(wall2, 2), "prints": (prints + prints2)[-1500:]}
        if res.get("status") not in RT.STATUSES:
            out["violations"] = [f"invalid status {res.get('status')!r}"]
        elif res.get("status") == "continue":
            out["violations"] = RT.validate_chunk(res.get("actions"), o["joint_cmd"], run.kin, RT.BOUNDS["invocation_steps"]) if res.get("actions") is not None else ["status 'continue' without actions"]
        return out
    except RT.CS.SandboxError as e:
        return {"stage": "sandbox", "error": str(e)[-800:]}
    finally:
        run.close()


def test(program, cases, label, stop_after):
    try:
        return {"result": ACQ.test(str(CASES), program, label, ",".join(cases), int(stop_after)), "detail": ""}
    except BaseException as e:  # noqa: BLE001  (SystemExit from the driver included)
        return {"result": None, "detail": f"{type(e).__name__}: {e}"[-600:]}


OPS = {"bounds": lambda m: {"bounds": RT.BOUNDS}, "run_python": lambda m: run_python(m["code"]), "check": lambda m: {"result": check(m["program"], m["case"], m["work"])},
       "test": lambda m: test(m["program"], m["cases"], m["label"], m["stop_after"])}

if __name__ == "__main__":
    assert not any(k.startswith("ANTHROPIC") for k in os.environ), "the tool host must not hold API credentials"
    for line in sys.stdin:
        m = json.loads(line)
        t = time.time()
        try:
            r = OPS[m["op"]](m)
        except Exception as e:  # noqa: BLE001
            r = {"host_error": f"{type(e).__name__}: {e}"[-600:]}
        OUT.write(json.dumps({**r, "host_s": round(time.time() - t, 2)}, default=str) + "\n")
