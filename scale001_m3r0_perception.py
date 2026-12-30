#!/usr/bin/env python3
"""SCALE001-M3-R0 runtime perception feasibility (offline, CPU, acquisition cases only).

  policy-venv/bin/python scale001_m3r0_perception.py <out_dir>

Inputs: the 12 frozen acquisition cases (out/m3/evidence/<case>/{history,trigger_obs}.npz = exactly what a capability
receives) and, for OFFLINE SCORING ONLY, the evaluation-only privileged recorder of the same replayed episodes
(out/m3/a_evidence/privileged). Nothing privileged is an input to any runtime quantity computed here: runtime
quantities use only the observation/history; privileged values are used to score them or to ask "is the object in
view / how big is it in pixels".

Checks: (1) calibration conventions (E vs cam2world_gl, E vs privileged camera poses, wrist cameras rigid on link6,
TCP projection stable in its own wrist view); (2) per camera: are the mug body, mug functional point and rack hook
point in the image, at what depth and pixel scale; (3) position-only IK reachability of a pre-grasp point above the
mug for each arm within the frozen bounds; (4) triangulation sensitivity from two calibrated views with ideal
correspondences plus pixel noise; (5) a generic, task-agnostic foreground test (change between the first and the
trigger head frame) scored against the privileged mug projection; (6) annotated contact sheets for visual review.
No mug-specific detector or controller is built."""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_m3_kin as kin  # noqa: E402

S = "/home/user/workspace/robot_policy/external/scale001/out/m3"
EVID, PRIV = f"{S}/evidence", f"{S}/a_evidence"
CAMS = ("head_camera", "left_camera", "right_camera")
GL2CV = np.diag([1.0, -1.0, -1.0])
rng = np.random.default_rng(0)


def load_npz(path):
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            v = z[k]
            v = str(v) if v.dtype.kind == "U" and v.ndim == 0 else v
            d = out
            for p in k.split("/")[:-1]:
                d = d.setdefault(p, {})
            d[k.split("/")[-1]] = v
    return out


def frames_list(h):
    fr = h["frames"]
    return [fr[k] for k in sorted(fr, key=lambda k: int(fr[k]["step"]))]


def cam_center(E):
    R, t = E[:, :3], E[:, 3]
    return -R.T @ t


def pose_center(p7):
    return np.asarray(p7[:3], float)


def project(cam, p):
    uv, depth = kin.project(cam["K"], cam["E"], np.asarray(p, float))
    return np.asarray(uv, float), float(depth)


def in_image(uv, depth, margin=0):
    return depth > 0 and margin <= uv[0] < 320 - margin and margin <= uv[1] < 240 - margin


def triangulate(cams, uvs):
    """Linear DLT from >=2 calibrated views (runtime method)."""
    A = []
    for cam, uv in zip(cams, uvs):
        P = cam["K"] @ cam["E"]
        A += [uv[0] * P[2] - P[0], uv[1] * P[2] - P[1]]
    X = np.linalg.svd(np.asarray(A))[2][-1]
    return X[:3] / X[3]


def priv_at(case, step):
    eps = [json.loads(l) for l in open(f"{PRIV}/record/episodes.jsonl")]
    ep = next(e for e in eps if e["plan"]["rollout"] == case)
    f = f"{PRIV}/privileged/priv_hanging_mug_seed{ep['seed']}_ep{ep['episode']:02d}.jsonl"
    L = [json.loads(l) for l in open(f)]
    return L[0], {r["step"]: r for r in L if r.get("step") is not None}


def main(out):
    os.makedirs(out, exist_ok=True)
    cases = [c["case"] for c in json.load(open(f"{EVID}/index.json"))["cases"]]
    rows, calib = [], {"E_vs_gl_max": 0.0, "head_center_vs_priv_m": [], "wrist_center_vs_priv_m": [], "wrist_rigid_std_m": [], "tcp_pixel_std_px": []}
    for case in cases:
        h, o = load_npz(f"{EVID}/{case}/history.npz"), load_npz(f"{EVID}/{case}/trigger_obs.npz")
        K = kin.Kinematics(f"{S.rsplit('/out', 1)[0]}/m3/robot/arx5_description_isaac.urdf", h["robot"]["base_pose"])
        head, by_step = priv_at(case, int(o["step"]))
        pr = by_step.get(int(o["step"])) or by_step[max(s for s in by_step if s <= int(o["step"]))]
        # ---------------------------------------------------------------- (1) calibration conventions
        for c in CAMS:
            cam = o["cameras"][c]
            c2w = np.asarray(cam["cam2world_gl"], float)
            Ecv = np.linalg.inv(c2w)[:3]
            Ecv[:3] = GL2CV @ Ecv[:3]
            calib["E_vs_gl_max"] = max(calib["E_vs_gl_max"], float(np.abs(Ecv - cam["E"]).max()))
        calib["head_center_vs_priv_m"].append(float(np.linalg.norm(cam_center(o["cameras"]["head_camera"]["E"]) - pose_center(head["cameras"]["head_camera"]["pose_at_reset"]))))
        for c in ("left_camera", "right_camera"):
            calib["wrist_center_vs_priv_m"].append(float(np.linalg.norm(cam_center(o["cameras"][c]["E"]) - pose_center(pr["wrist_cameras"][c]))))
        for side, c in (("left", "left_camera"), ("right", "right_camera")):
            rel, pix = [], []
            for f in frames_list(h) + [o]:
                q = np.asarray(f["joint_measured"], float)
                q6 = q[:6] if side == "left" else q[6:12]
                T6 = K.fk(side, q6)["link6"]
                Cw = np.linalg.inv(np.r_[f["cameras"][c]["E"], [[0, 0, 0, 1]]])
                rel.append((np.linalg.inv(T6) @ Cw)[:3, 3])
                pix.append(project(f["cameras"][c], K.fk(side, q6)["tcp"][:3, 3])[0])
            calib["wrist_rigid_std_m"].append(float(np.std(rel, 0).max()))
            calib["tcp_pixel_std_px"].append(float(np.std(pix, 0).max()))
        # ---------------------------------------------------------------- (2) visibility and pixel scale (privileged = scoring only)
        mug_c = np.asarray(pr["objects"]["039_mug"][:3])
        mug_f = np.asarray(pr["functional_points"]["mug"][0])
        rack_f = np.asarray(pr["functional_points"]["rack"][0])
        rack_c = np.asarray(pr["objects"]["040_rack"][:3])
        vis = {}
        for c in CAMS:
            cam = o["cameras"][c]
            v = {}
            for name, p in (("mug_center", mug_c), ("mug_functional", mug_f), ("rack_hook", rack_f), ("rack_base", rack_c)):
                uv, d = project(cam, p)
                v[name] = {"in_image": in_image(uv, d), "uv": [round(float(x), 1) for x in uv], "depth_m": round(d, 3)}
            d = v["mug_center"]["depth_m"]
            v["mug_diameter_px"] = round(float(cam["K"][0, 0] * 0.08 / d), 1) if d > 0 else None   # nominal 8 cm body
            v["handle_px"] = round(float(cam["K"][0, 0] * 0.015 / d), 1) if d > 0 else None          # nominal 1.5 cm handle section
            vis[c] = v
        # ---------------------------------------------------------------- (3) reachability of a pre-grasp point (position-only IK, frozen bounds)
        lo, hi = np.asarray(h["robot"]["bounds_lo"]), np.asarray(h["robot"]["bounds_hi"])
        reach = {}
        for side, sl, q0 in (("left", slice(0, 6), o["joint_cmd"][:6]), ("right", slice(7, 13), o["joint_cmd"][7:13])):
            T = np.eye(4)
            T[:3, 3] = mug_c + [0, 0, 0.10]
            q, info = K.ik(side, T, np.asarray(q0, float), orientation=False, lower=lo[sl], upper=hi[sl], iters=400)
            reach[side] = {"converged": bool(info["converged"]), "pos_err_m": round(float(info["pos_err_m"]), 4)}
        # ---------------------------------------------------------------- (4) two-view triangulation sensitivity (ideal correspondence + noise)
        tri = {}
        for pair in (("head_camera", "right_camera"), ("head_camera", "left_camera"), ("left_camera", "right_camera")):
            if all(vis[c]["mug_center"]["in_image"] for c in pair):
                cams = [o["cameras"][c] for c in pair]
                ideal = [project(cm, mug_c)[0] for cm in cams]
                errs = {}
                for sig in (1.0, 3.0, 6.0):
                    e = [np.linalg.norm(triangulate(cams, [u + rng.normal(0, sig, 2) for u in ideal]) - mug_c) for _ in range(200)]
                    errs[f"sigma_{sig:g}px_median_mm"] = round(1000 * float(np.median(e)), 1)
                tri["+".join(c.split("_")[0] for c in pair)] = errs
        # ---------------------------------------------------------------- (5) generic foreground (first stored head frame vs trigger head frame)
        f0 = frames_list(h)[0]
        a = cv2.GaussianBlur(f0["images"]["head_camera"], (5, 5), 0).astype(int)
        b = cv2.GaussianBlur(o["images"]["head_camera"], (5, 5), 0).astype(int)
        mask = (np.abs(a - b).sum(2) > 60).astype(np.uint8)
        uvm = vis["head_camera"]["mug_center"]
        fg = {"first_frame_step": int(f0["step"]), "changed_fraction": round(float(mask.mean()), 3)}
        if uvm["in_image"]:
            u, v = int(uvm["uv"][0]), int(uvm["uv"][1])
            r = max(4, int(vis["head_camera"]["mug_diameter_px"] / 2))
            fg["changed_near_mug"] = round(float(mask[max(0, v - r):v + r, max(0, u - r):u + r].mean()), 2)
        rows.append({"case": case, "step": int(o["step"]), "mug_center_world": [round(float(x), 3) for x in mug_c], "mug_z_above_table_m": round(float(mug_c[2] - 0.741), 3),
                     "mug_on_table_contact": any(c[0] == "039_mug" and c[1] == "table" for c in pr["contacts"]), "mug_rack_contact": any("040_rack" in c[:2] and "039_mug" in c[:2] for c in pr["contacts"]),
                     "visibility": vis, "reach_pregrasp_10cm": reach, "triangulation": tri, "foreground": fg})
        # ---------------------------------------------------------------- (6) annotated sheet (privileged marks drawn for human review only)
        ims = []
        for c in CAMS:
            im = cv2.resize(o["images"][c].copy(), (640, 480), interpolation=cv2.INTER_NEAREST)
            for name, col in (("mug_center", (255, 0, 0)), ("mug_functional", (255, 255, 0)), ("rack_hook", (0, 128, 255)), ("rack_base", (0, 255, 0))):
                x = vis[c][name]
                if x["in_image"]:
                    cv2.circle(im, (int(2 * x["uv"][0]), int(2 * x["uv"][1])), 9, col, 2)
            cv2.putText(im, c, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            ims.append(im)
        cv2.imwrite(f"{out}/sheet_{case}.jpg", cv2.cvtColor(np.concatenate(ims, 1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    summ = {k: (round(v, 9) if isinstance(v, float) else {"max": round(max(v), 6), "median": round(float(np.median(v)), 6)}) for k, v in calib.items()}
    agg = {c: {n: sum(r["visibility"][c][n]["in_image"] for r in rows) for n in ("mug_center", "mug_functional", "rack_hook", "rack_base")} for c in CAMS}
    res = {"cases": len(rows), "calibration": summ, "in_image_counts": agg,
           "mug_in_any_camera": sum(any(r["visibility"][c]["mug_center"]["in_image"] for c in CAMS) for r in rows),
           "mug_in_two_or_more": sum(sum(r["visibility"][c]["mug_center"]["in_image"] for c in CAMS) >= 2 for r in rows),
           "reach_pregrasp": {s: sum(r["reach_pregrasp_10cm"][s]["converged"] for r in rows) for s in ("left", "right")},
           "rows": rows}
    json.dump(res, open(f"{out}/perception_feasibility.json", "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))


if __name__ == "__main__":
    main(sys.argv[1])
