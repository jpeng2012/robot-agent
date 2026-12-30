#!/usr/bin/env python3
"""SCALE001-M3-P2-S0 geometric-proposal enumeration (policy-venv; CPU; no model call). DIAGNOSTIC ONLY.

  python scale001_s0_proposals.py run <partition> <condition>      -> external/scale001/out/s0/proposals_<part>_<cond>.jsonl
  python scale001_s0_proposals.py check <partition>                 selected proposal == frozen v4 output (P2 per-item records)

The frozen P2 detector v4 (docs/scale001/p2/session/selected.py, sha256 83a41836..., NOT modified) is executed only
inside the unchanged M3 sandbox (scale001_m3_runtime.open_sandbox), fresh per image, exactly as the P2 runner does. The
cell function below calls v4's OWN methods in v4's own order (rng reset to RandomState(0), _prep, _cands(..., 0.17),
_evaluate, _plaus), so the enumeration consumes the detector's random stream identically and the selected proposal
(first maximum of the plausibility score s > 0) is v4's output; `check` verifies this against the P2 evaluation records.
Every candidate component is recorded: plausibility s (-1 = rejected by v4's gates), its geometry features and its
filled mask (run-length encoded). Labels (on-mug fraction, IoU, wrong-object category) are attached on the HOST by the
frozen P2 scorer; nothing label-derived enters the sandbox."""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_m3_runtime as RT  # noqa: E402
import scale001_p2_runner as RU  # noqa: E402
import scale001_p2_scorer as S  # noqa: E402

V4 = ROOT / "docs/scale001/p2/session/selected.py"
V4_SHA = "83a4183658808885de4152f62b13b92de26304daaef2189255c90ccad0ca7620"
OUT = S.OUT / "s0"
FEATS = ("r", "L", "cov", "fcap", "planar", "taper", "n_in", "frac", "fs", "area")
PRELUDE = RU.PRELUDE + r'''
def s0_props(path, depth_mode, seed):
    np = __import__("numpy")
    ndi = __import__("scipy.ndimage", fromlist=["x"])
    z = np.load(path)
    obs = {"camera": "head_camera", "rgb": np.array(z["rgb_head_camera"]), "K": np.array(z["K_head_camera"]), "E": np.array(z["E_head_camera"]),
           "depth": None if depth_mode == "none" else _perturb(np, np.array(z["depth_head_camera"]), depth_mode, seed)}
    g = {"__name__": "__provider__", "__builtins__": __builtins__}
    exec(_D["code"], g)
    det = g["ObjectDetector"]()
    det.rng = np.random.RandomState(0)                    # exactly as v4.detect()
    im, Pw, D, zz, M, edge = det._prep(obs)
    out, best, bs = [], None, 0
    for k, mm in enumerate(det._cands(Pw, zz, M, edge, 0.17)):
        cf = det._evaluate(mm, Pw, M, im)
        if cf is None:
            out.append({"k": k, "s": None})
            continue
        s = det._plaus(cf)
        mf = ndi.binary_fill_holes(ndi.binary_closing(cf["sel"], iterations=2))
        ys, xs = np.nonzero(mf)
        rec = {"k": k, "s": float(s), "feat": {f: (float(cf[f]) if f in cf else None) for f in %r},
               "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None, "mask_rle": _rle(mf) if len(xs) else None}
        out.append(rec)
        if s > bs:
            bs, best = s, k
    return {"proposals": out, "selected": best}
''' % (FEATS,)


def run(part, cond):
    assert hashlib.sha256(V4.read_bytes()).hexdigest() == V4_SHA, "v4 changed"
    OUT.mkdir(parents=True, exist_ok=True)
    roots = {coll: inp for _, coll, inp, _ in S.roots(part)}
    binds = [(V4.parent, "/cap")] + [(inp, f"/src/{c}") for c, inp in roots.items()]
    T = S.truth(part)
    sb, t0, n = None, time.time(), 0
    with open(OUT / f"proposals_{part}_{cond}.jsonl", "w") as fo:
        for iid in S.items(part):
            if sb is None:
                sb = RT.open_sandbox(binds, limits={"cell_timeout_s": 20.0})
                r = sb.run_cell(PRELUDE)
                assert not r["error"], r["error"][-400:]
                res, err, _, _ = RT._cell(sb, f"print({RT.SENT!r} + _j.dumps(p2_load('/cap/{V4.name}')))")
                assert not err, err[-400:]
            src, coll, ep, step = iid.split("/")
            res, err, _, wall = RT._cell(sb, f"print({RT.SENT!r} + _j.dumps(s0_props('/src/{coll}/{ep}/{step}.npz', {RU.CONDITIONS[cond]!r}, {RU.seed_of(iid)})))")
            rec = {"item": iid, "condition": cond, "wall_s": round(wall, 4)}
            if err or not isinstance(res, dict):
                rec["error"] = (err or "no result").strip().splitlines()[-1][:300]
                sb.close()
                sb = None
            else:
                rec["selected"] = res["selected"]
                t = T[iid]
                for p in res["proposals"]:            # host-side labels (trusted evaluator only)
                    if p.get("mask_rle") is None:
                        continue
                    lab = S.score_item(t, {"status": "detected", "bbox": p["bbox"], "mask_rle": p["mask_rle"]}, True)
                    p["label"] = {"outcome": lab["outcome"], "iou": lab.get("iou"), "wrong_category": lab.get("wrong_category")}
                rec["proposals"] = res["proposals"]
                rec["truth"] = {k: t.get(k) for k in ("vis", "scene", "task", "distribution", "stratum", "tipped", "phase", "collection")}
            fo.write(json.dumps(rec) + "\n")
            n += 1
    if sb is not None:
        sb.close()
    print(json.dumps({"partition": part, "condition": cond, "items": n, "wall_s": round(time.time() - t0, 1)}))


def check(part):
    """The selected proposal reproduces v4's frozen P2 output (status and bbox) on every item."""
    per_est = {}
    src = {"dev": "traces/scale001_p2/final/dev/estimates_dev_rgbd.jsonl", "confirmation": "traces/scale001_p2/final/confirmation/estimates_confirmation_rgbd.jsonl",
           "acquisition": "traces/scale001_p2/final/acquisition/v4/estimates_acquisition_rgbd.jsonl"}[part]
    for ln in open(ROOT / src):
        e = json.loads(ln)
        per_est[e["item"]] = (e.get("status"), e.get("bbox"))
    bad = []
    for ln in open(OUT / f"proposals_{part}_rgbd.jsonl"):
        r = json.loads(ln)
        sel = r.get("selected")
        mine = ("detected", next(p["bbox"] for p in r["proposals"] if p["k"] == sel)) if sel is not None else (per_est[r["item"]][0] if per_est[r["item"]][0] != "detected" else "not_found", None)
        if (mine[0] == "detected") != (per_est[r["item"]][0] == "detected") or (mine[0] == "detected" and mine[1] != per_est[r["item"]][1]):
            bad.append(r["item"])
    print(json.dumps({"partition": part, "items": len(per_est), "mismatches": len(bad), "examples": bad[:5]}))
    return bad


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "run":
        run(a[1], a[2])
    elif len(a) == 2 and a[0] == "check":
        check(a[1])
    else:
        sys.exit(__doc__)
