#!/usr/bin/env python3
"""SCALE001-M3-P1 tool host (policy-venv; started by scale001_p1_coder.py WITHOUT any ANTHROPIC* variable). Executes
the coding agent's tools so that the process holding the API key never hosts a sandbox, reads labels or imports
simulator-side code. JSON lines on stdin -> one JSON line per request on the original stdout:

  {"op": "run_python", "code": str}                 -> {"text", "images": [b64 jpeg], "is_error"}
        persistent analysis sandbox; /data = the ACQUISITION partition's agent views only (out/p1/views/acquisition)
  {"op": "check", "program": path, "item": id}      -> {"result": raw provider output for one acquisition item (no truth)}
  {"op": "score", "program": path, "condition": c, "show": [item ids <= 4], "work": dir}
        -> {"result": scale001_p1_scorer.feedback(...) on the acquisition partition, "images": [b64 jpeg]}
           images: the head-camera image of each requested item with the candidate's OWN estimate projected (green
           cross: position; blue dot: handle keypoint). Never ground truth, offsets or directions.

Labels are read here (scorer, outside every sandbox) only for the acquisition partition, and only aggregates and
per-item buckets leave this process."""
import base64
import json
import os
import sys
import time
from pathlib import Path

OUT = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import scale001_m3_runtime as RT  # noqa: E402
import scale001_p1_runner as RN  # noqa: E402
import scale001_p1_scorer as SC  # noqa: E402

P1 = RT.EXT / "out/p1"
ACQ_VIEWS = RN.VIEWS / "acquisition"
CONDITIONS = tuple(RN.CONDITIONS)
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
def _json_sizes():
    return '[' + ','.join(str(len(b)) for b in _IMGS) + ']'
"""
CHUNK = 2900
_an = {"sb": None}
CELL_S = float(os.environ.get("P1_CELL_S", "120"))


def _fetch_images(sb):
    r = sb.run_cell("print(_json_sizes())")
    sizes = json.loads(r["stdout"].strip().splitlines()[-1])
    out = []
    for i, n in enumerate(sizes):
        parts = [bytes.fromhex(sb.run_cell(f"print(_IMGS[{i}][{a}:{a + CHUNK}].hex())")["stdout"].strip()) for a in range(0, n, CHUNK)]
        out.append(base64.b64encode(b"".join(parts)).decode())
    sb.run_cell("_IMGS.clear()")
    return out


def run_python(code):
    if _an["sb"] is None:
        _an["sb"] = RT.open_sandbox([(ACQ_VIEWS, "/data")], limits={"cell_timeout_s": CELL_S, "cpu_s": 3 * 3600})
        r = _an["sb"].run_cell(PRELUDE)
        if r["error"]:
            raise RuntimeError("analysis prelude failed: " + r["error"][-300:])
    try:
        r = _an["sb"].run_cell(code)
        imgs = _fetch_images(_an["sb"])
    except RT.CS.SandboxError as e:
        _an["sb"] = None
        return {"text": f"The sandbox session ended ({e}); a new one starts on the next call and earlier variables are gone.", "images": [], "is_error": True}
    text = ((r["stdout"] or "") + (("\n" + r["error"]) if r["error"] else ""))[-8000:] or "(no output)"
    return {"text": text, "images": imgs, "is_error": bool(r["error"])}


def _views():
    return sorted(p for p in ACQ_VIEWS.iterdir() if p.is_dir())


def items():
    out = []
    for v in _views():
        for ep in sorted(p for p in v.iterdir() if p.is_dir()):
            out += [RN.item_id(v, ep.name, f) for f in sorted(ep.glob("s*.npz"))]
    return out


def check(program, item):
    coll, tag, step = item.split("/")
    v = ACQ_VIEWS / coll
    if not (v / tag / f"{step}.npz").exists():
        return {"error": "unknown acquisition item"}
    rn = RN.Runner(program, v, "rgbd")
    try:
        recs = rn.episode(tag, only={item})
        return {"capabilities": rn.capabilities, "output": recs[0] if recs else None, "note": "reset() was called just before this single item (no history)"}
    finally:
        rn.close()


_truth = {}


def _acq_truth():
    if not _truth:
        ids = set(items())
        for v in _views():
            T = SC.truth(P1 / v.name)
            _truth.update({i: t for i, t in T.items() if i in ids})
    return _truth


def _overlay(item, est):
    coll, tag, step = item.split("/")
    z = np.load(ACQ_VIEWS / coll / tag / f"{step}.npz")
    img = np.ascontiguousarray(z["rgb_head_camera"])
    K, E = z["K_head_camera"], z["E_head_camera"]

    def proj(p, frame):
        pw = SC.to_world(p, frame, None if frame == "world" else z[f"E_{frame}"])
        pc = E[:, :3] @ pw + E[:, 3]
        return None if pc[2] <= 0 else (int(round(K[0, 0] * pc[0] / pc[2] + K[0, 2])), int(round(K[1, 1] * pc[1] / pc[2] + K[1, 2])))
    big = cv2.resize(img, (640, 480), interpolation=cv2.INTER_NEAREST)
    txt = f"{item} {est.get('status') if est else 'no output'}"
    if est and est.get("position") and est.get("frame") in ("world",) + SC.CAMS:
        uv = proj(est["position"], est["frame"])
        if uv:
            cv2.drawMarker(big, (uv[0] * 2, uv[1] * 2), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
        h = (est.get("keypoints") or {}).get("handle")
        if h:
            uvh = proj(h, est["frame"])
            if uvh:
                cv2.circle(big, (uvh[0] * 2, uvh[1] * 2), 5, (0, 0, 255), -1)
    cv2.putText(big, txt[:70], (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    return base64.b64encode(cv2.imencode(".jpg", cv2.cvtColor(big, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])[1].tobytes()).decode()


def score(program, condition, show, work):
    if condition not in CONDITIONS:
        return {"result": {"error": f"unknown condition; one of {list(CONDITIONS)}"}, "images": []}
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    est_f = work / f"estimates_{condition}.jsonl"
    summ = RN.run(program, est_f, condition, _views())
    est = {e["item"]: e for e in map(json.loads, open(est_f))}
    T = _acq_truth()
    cams = RN.CONDITIONS[condition][0]
    m, per = SC.score(T, est, rho0=FROZEN_RHO0(), cams=cams)
    fb = SC.feedback(m, per)
    fb["runner"] = {"items": summ["items"], "wall_s": summ["wall_s"], "capabilities": summ["capabilities"], "condition": condition}
    errs = [e["error"] for e in est.values() if e.get("error")]
    fb["runner_error_examples"] = sorted(set(errs))[:5]
    json.dump({"metrics": m, "feedback": fb}, open(work / f"score_{condition}.json", "w"), default=str)
    imgs = [_overlay(i, est.get(i)) for i in (show or [])[:4] if i in T]
    return {"result": fb, "images": imgs}


def FROZEN_RHO0():
    f = ROOT / "docs/scale001/p1/frozen_protocol.json"
    return json.loads(f.read_text())["visibility"]["rho0"] if f.exists() else None


OPS = {"run_python": lambda m: run_python(m["code"]), "items": lambda m: {"items": items()}, "check": lambda m: {"result": check(m["program"], m["item"])},
       "score": lambda m: score(m["program"], m.get("condition", "rgbd"), m.get("show"), m["work"])}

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
