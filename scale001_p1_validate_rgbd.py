#!/usr/bin/env python3
"""SCALE001-M3-P1 RGB-D sensor-interface validation (EVALUATION SIDE; uses labels and the privileged record).

  python scale001_p1_validate_rgbd.py <collection_dir> <out.json> [integrity: <tag_off> <tag_on>]

Checks, per keyframe and camera where applicable:
  integrity      recorder OFF vs ON (same replayed case, same process): runtime record (joints, gripper, TCP, camera
                 calibration, every step) and privileged record (object poses, contacts, every step) identical
  calibration    K and E of the sensor file == the runtime record's camera calibration of the same step
  units/type     depth float32 metres; range of valid values; fraction of 0 (= no measurement) pixels
  z vs range     table pixels (segmentation: not mug/rack/robot... approximated as pixels whose back-projection under
                 the z-depth model lies within 1 cm of the table height) -- a plane fit of the back-projected table
                 under the optical-axis model vs under the Euclidean-range model; the model with the flat, horizontal
                 table at the scene's table height is the right one
  back-projection mug-mask pixels (segmentation) back-projected with depth, K, E: distance to the mug's geometric
                 centre (pose + asset bbox centre); all within the mug's bounding radius if units, frame and
                 synchronisation are right
  segmentation   the projected mug centre falls inside the segmentation bounding box (head camera, mug visible)
  sync           label mug pose at step s == privileged-record mug pose at step s
  RGB alignment  the sensor RGB at step s vs the evaluator's native-resolution JPEG of the observation the policy
                 predicted from at step s (record/ep<NN>_seed<seed>/frames_native/s<step>_*_<cam>.jpg): mean absolute
                 difference (JPEG noise only if aligned and synchronous); control: the same JPEG vs the PREVIOUS keyframe"""
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_p1_scorer as SC  # noqa: E402

CAMS = SC.CAMS


def backproject(d, K, E, v, u, model="z"):
    z = d[v, u].astype(np.float64)
    x, y = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    if model == "range":                                   # if the stored value were the Euclidean range along the ray
        z = z / np.sqrt(1 + x * x + y * y)
    pc = np.stack([x * z, y * z, z], 1)
    return (pc - E[:, 3]) @ E[:, :3]


def lab_every(coll, tag):
    st = sorted(int(f.stem[1:]) for f in (coll / "sensor" / f"sensor_{tag}").glob("s*.npz"))
    return st[1] - st[0] if len(st) > 1 else 10


def _jsonl(f):
    return [json.loads(l) for l in open(f)]


def integrity(coll, tag_off, tag_on):
    out = {}
    for kind, pat in (("runtime", "rt/rt_{}.jsonl"), ("privileged", "privileged/priv_{}.jsonl")):
        a, b = coll / pat.format(tag_off), coll / pat.format(tag_on)
        if not (a.exists() and b.exists()):
            out[kind] = {"missing": [str(p) for p in (a, b) if not p.exists()]}
            continue
        A = [r for r in _jsonl(a) if "step" in r]
        B = [r for r in _jsonl(b) if "step" in r]
        drop = ("wall", "t", "time", "wall_s", "t_server", "header")
        strip = lambda r: {k: v for k, v in r.items() if k not in drop}  # noqa: E731
        n = min(len(A), len(B))
        diff = [A[i]["step"] for i in range(n) if strip(A[i]) != strip(B[i])]
        out[kind] = {"steps_off": len(A), "steps_on": len(B), "compared": n, "differing_steps": len(diff), "first_differing": diff[:5],
                     "keys": sorted(strip(A[0])) if A else []}
    return out


def main(coll, out_path, tag_off=None, tag_on=None):
    coll = Path(coll)
    res = {"collection": coll.name}
    if tag_off:
        res["integrity"] = integrity(coll, tag_off, tag_on)
    rows = {k: [] for k in ("calib_K", "calib_E", "zero_frac", "dmin", "dmax", "mug_bp_dist_p95", "mug_bp_dist_max", "plane_z_rms", "plane_range_rms", "plane_z_med_dev",
                            "plane_range_med_dev", "seg_centre_inside", "sync_pose_err", "rgb_mad", "rgb_mad_prev_keyframe")}
    for lf in sorted((coll / "labels").glob("label_*.jsonl")):
        tag = lf.stem[len("label_"):]
        rt = {r["step"]: r for r in _jsonl(coll / "rt" / f"rt_{tag}.jsonl") if "step" in r} if (coll / "rt" / f"rt_{tag}.jsonl").exists() else {}
        pf = coll / "privileged" / f"priv_{tag}.jsonl"
        priv = {r["step"]: r for r in _jsonl(pf) if r.get("step") is not None} if pf.exists() else {}
        for lab in _jsonl(lf):
            s = lab["step"]
            z = np.load(coll / "sensor" / f"sensor_{tag}" / f"s{s:04d}.npz")
            mk = np.load(coll / "labels" / f"mask_{tag}" / f"s{s:04d}.npz")
            if lab.get("mug_present", True):
                cen, axis, corners = SC.mug_geometry(lab["mug_pose"], lab["mug_model_id"])
                rad = 0.5 * float(np.linalg.norm(np.asarray(SC.GEOM[str(lab["mug_model_id"])]["extents"]) * np.asarray(SC.GEOM[str(lab["mug_model_id"])]["scale"])))
                if s in priv and "objects" in priv[s] and "039_mug" in priv[s]["objects"]:
                    rows["sync_pose_err"].append(float(np.linalg.norm(np.asarray(priv[s]["objects"]["039_mug"][:3]) - np.asarray(lab["mug_pose"][:3]))))
            for c in CAMS:
                d, K, E = z[f"depth_{c}"], z[f"K_{c}"], z[f"E_{c}"]
                if s in rt and c in rt[s].get("cameras", {}):
                    rows["calib_K"].append(float(np.abs(K - np.asarray(rt[s]["cameras"][c]["intrinsic_cv"])).max()))
                    rows["calib_E"].append(float(np.abs(E - np.asarray(rt[s]["cameras"][c]["extrinsic_cv"])).max()))
                v = d > 0
                rows["zero_frac"].append(float(1 - v.mean()))
                if v.any():
                    rows["dmin"].append(float(d[v].min()))
                    rows["dmax"].append(float(d[v].max()))
                m = np.unpackbits(mk[f"mug_{c}"])[: d.size].reshape(d.shape).astype(bool)
                if lab.get("mug_present", True) and (m & v).sum() >= 30:
                    vv, uu = np.nonzero(m & v)
                    P = backproject(d, K, E, vv, uu)
                    dist = np.linalg.norm(P - cen, axis=1)
                    rows["mug_bp_dist_p95"].append(float(np.quantile(dist, 0.95)) / rad)
                    rows["mug_bp_dist_max"].append(float(dist.max()) / rad)
                if c == "head_camera":
                    vv, uu = np.nonzero(v & ~m)
                    k = np.linspace(0, len(vv) - 1, min(len(vv), 20000)).astype(int)
                    vv, uu = vv[k], uu[k]
                    for model in ("z", "range"):
                        P = backproject(d, K, E, vv, uu, model)
                        hist, edges = np.histogram(P[:, 2], bins=np.arange(0.5, 1.2, 0.002))
                        tz = edges[np.argmax(hist)] + 0.001
                        T = P[np.abs(P[:, 2] - tz) < 0.01] if model == "z" else P[np.abs(P[:, 2] - tz) < 0.03]
                        if len(T) > 200:
                            A = np.c_[T[:, 0], T[:, 1], np.ones(len(T))]
                            coef, *_ = np.linalg.lstsq(A, T[:, 2], rcond=None)
                            rows[f"plane_{model}_rms"].append(float(np.sqrt(np.mean((A @ coef - T[:, 2]) ** 2))))
                            rows[f"plane_{model}_med_dev"].append(float(np.median(T[:, 2]) - 0.74))
                    if lab.get("mug_present", True) and lab["cams"][c]["mug_px"] >= 150:
                        pc = E[:, :3] @ cen + E[:, 3]
                        uv = (K @ pc)[:2] / pc[2]
                        x0, y0, x1, y1 = lab["cams"][c]["mug_bbox"]
                        rows["seg_centre_inside"].append(float(x0 - 2 <= uv[0] <= x1 + 2 and y0 - 2 <= uv[1] <= y1 + 2))
            ep, seed = int(tag.split("_ep")[1]), int(tag.split("_seed")[1].split("_ep")[0])
            for c in CAMS:
                fn = sorted(glob.glob(str(coll / "record" / f"ep{ep:02d}_seed{seed}" / "frames_native" / f"s{s:04d}_*_{c}.jpg")))
                if fn:
                    img = cv2.cvtColor(cv2.imread(fn[0]), cv2.COLOR_BGR2RGB).astype(np.int32)
                    rows["rgb_mad"].append(float(np.abs(img - z[f"rgb_{c}"].astype(np.int32)).mean()))
                    prev = coll / "sensor" / f"sensor_{tag}" / f"s{s - lab_every(coll, tag):04d}.npz"
                    if prev.exists():
                        rows["rgb_mad_prev_keyframe"].append(float(np.abs(img - np.load(prev)[f"rgb_{c}"].astype(np.int32)).mean()))
    q = lambda x: {"n": len(x), "min": float(np.min(x)), "median": float(np.median(x)), "p95": float(np.quantile(x, 0.95)), "max": float(np.max(x))} if x else {"n": 0}  # noqa: E731
    res["checks"] = {k: q(v) for k, v in rows.items()}
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
