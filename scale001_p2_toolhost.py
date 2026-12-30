#!/usr/bin/env python3
"""SCALE001-M3-P2 tool host (policy-venv; started by scale001_p2_coder.py WITHOUT any ANTHROPIC* variable). Executes
the coding agent's tools so that the process holding the API key never hosts a sandbox, reads labels or imports
simulator-side code. JSON lines on stdin -> one JSON line per request on the original stdout:

  {"op": "run_python", "code": str}             -> {"text", "images": [b64 jpeg], "is_error"}
        persistent analysis sandbox; /data/<collection> = the ACQUISITION pool's provider inputs only (P1 / D1
        acquisition agent views, P2 acquisition_supplement inputs/), /meta/index.json = item list. No label directory.
  {"op": "check", "program": path, "item": id}  -> {"result": raw provider output on one acquisition item (mask summarized)}
  {"op": "score", "program": path, "condition": c, "show": [ids <= 4], "work": dir}
        -> {"result": scale001_p2_scorer.feedback(...) on the acquisition pool, "images": [b64 jpeg]}
           images: the head-camera image of each requested item with the candidate's OWN region drawn (mask outline
           green, bbox yellow). Never a true mask, box, pose, model id or offset.

Labels are read here (trusted scorer, outside every sandbox) only for the acquisition pool, and only aggregates, outcome
categories and IoU buckets leave this process."""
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
import scale001_p1_toolhost as P1T  # noqa: E402
import scale001_p2_runner as RU  # noqa: E402
import scale001_p2_scorer as S  # noqa: E402

PART = "acquisition"
INDEX_DIR = S.OUT / "p2/agent_index"
CONDITIONS = tuple(RU.CONDITIONS)
_an = {"sb": None}
_cache = {}


def _items():
    if "items" not in _cache:
        _cache["items"] = S.items(PART)
    return _cache["items"]


def _truth():
    if "T" not in _cache:
        _cache["T"] = S.truth(PART)
    return _cache["T"]


def write_index():
    idx = {}
    for i in _items():
        src, coll, ep, step = i.split("/")
        idx.setdefault(coll, {}).setdefault(ep, []).append(step)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    (INDEX_DIR / "index.json").write_text(json.dumps({"layout": "/data/<collection>/<episode>/<step>.npz (P1 / D1 files hold three cameras and proprioception; the P2 contract uses the *_head_camera arrays only)",
                                                      "item_id": "<src>/<collection>/<episode>/<step>, src p1 | d1 | p2", "collections": idx}))


def run_python(code):
    if _an["sb"] is None:
        write_index()
        binds = [(inp, f"/data/{coll}") for _, coll, inp, _ in S.roots(PART)] + [(INDEX_DIR, "/meta")]
        _an["sb"] = RT.open_sandbox(binds, limits={"cell_timeout_s": P1T.CELL_S, "cpu_s": 3 * 3600})
        r = _an["sb"].run_cell(P1T.PRELUDE)
        if r["error"]:
            raise RuntimeError("analysis prelude failed: " + r["error"][-300:])
    try:
        r = _an["sb"].run_cell(code)
        imgs = P1T._fetch_images(_an["sb"])
    except RT.CS.SandboxError as e:
        _an["sb"] = None
        return {"text": f"The sandbox session ended ({e}); a new one starts on the next call and earlier variables are gone.", "images": [], "is_error": True}
    text = ((r["stdout"] or "") + (("\n" + r["error"]) if r["error"] else ""))[-8000:] or "(no output)"
    return {"text": text, "images": imgs, "is_error": bool(r["error"])}


def _summ(e):
    e = dict(e)
    if e.get("mask_rle") is not None:
        m = S.rle_decode(e.pop("mask_rle"))
        e["mask_summary"] = {"pixels": int(m.sum())}
    return e


def check(program, item):
    if item not in set(_items()):
        return {"error": "unknown acquisition item"}
    rn = RU.Runner(program, PART)
    try:
        return {"capabilities": rn.capabilities, "output": _summ(rn.item(item, "rgbd")), "note": "fresh module and instance for this item (stateless)"}
    finally:
        rn.close()


def _overlay(item, e):
    src, coll, ep, step = item.split("/")
    inp = dict((c, i) for _, c, i, _ in S.roots(PART))[coll]
    img = np.ascontiguousarray(np.load(inp / ep / f"{step}.npz")["rgb_head_camera"])
    big = cv2.resize(img, (640, 480), interpolation=cv2.INTER_NEAREST)
    if e and e.get("mask_rle") is not None:
        m = cv2.resize(S.rle_decode(e["mask_rle"]).astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
        cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(big, cnt, -1, (0, 255, 0), 2)
    if e and e.get("bbox"):
        x0, y0, x1, y1 = e["bbox"]
        cv2.rectangle(big, (2 * x0, 2 * y0), (2 * x1 + 1, 2 * y1 + 1), (255, 255, 0), 1)
    cv2.putText(big, f"{item} {(e or {}).get('status', 'no output')} {(e or {}).get('confidence', '')}"[:80], (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
    return base64.b64encode(cv2.imencode(".jpg", cv2.cvtColor(big, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])[1].tobytes()).decode()


def score(program, condition, show, work):
    if condition not in CONDITIONS:
        return {"result": {"error": f"unknown condition; one of {list(CONDITIONS)}"}, "images": []}
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    est_f = work / f"estimates_{condition}.jsonl"
    summ = RU.run(program, PART, condition, est_f)
    est = {e["item"]: e for e in map(json.loads, open(est_f))}
    mask_contract = "mask" in ((summ.get("capabilities") or {}).get("outputs") or [])
    m, per = S.score(_truth(), est, mask_contract)
    fb = S.feedback(m, per)
    fb["runner"] = {"items": summ["items"], "wall_s": summ["wall_s"], "capabilities": summ["capabilities"], "condition": condition, "mask_contract": mask_contract}
    fb["runner_error_examples"] = sorted({e["error"] for e in est.values() if e.get("error")})[:5]
    json.dump({"metrics": m, "feedback": fb}, open(work / f"score_{condition}.json", "w"), default=str)
    imgs = [_overlay(i, est.get(i)) for i in (show or [])[:4] if i in est]
    return {"result": fb, "images": imgs}


OPS = {"run_python": lambda m: run_python(m["code"]), "items": lambda m: {"items": _items()}, "check": lambda m: {"result": check(m["program"], m["item"])},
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
