#!/usr/bin/env python3
"""SCALE001-M4-R0 CPU diagnostics on EXISTING development traces (M1-B2a / M1-B2b, seeds 3110-3119; no simulator, no GPU).

  policy-venv/bin/python scale001_m4r0_cpu.py tcpfloor <out.json>    commanded TCP height at pi0.5's own gripper closings
                                                                     vs the frozen M3 action floor (min_tcp_z_m)
  policy-venv/bin/python scale001_m4r0_cpu.py blocks <out.json>      RGB observability of block position and of the
                                                                     stack relation (stack_blocks_three)

`blocks` protocol (fixed before any output existed; a conventional generic tool, NOT a provider or candidate):
  input  = the policy's own head-camera frames (frames_native/*_head_camera.jpg, 320x240: what a capability receives)
           + head-camera intrinsics and pose (runtime calibration);
  colour = HSV, S >= 0.45, V >= 0.20; red H < 12 or > 168, green 45-85, blue 100-130 (OpenCV 0-180 scale); largest
           8-connected component >= 12 px per colour;
  position = ray through the component centroid intersected with z = 0.765 m (a 5 cm cube resting on the table);
           scored only where the ground-truth block rests on the table (|z - 0.765| < 0.005) -> xy error;
  relation  "block2 on block1" (green on red) and "block3 on block2" (blue on green), image rule: both visible,
           |u_top - u_bottom| < 0.6 x bottom width and 0 < v_bottom - v_top < 1.6 x bottom height;
           ground truth (evaluation only): xy distance < 0.025 m and z difference 0.04-0.06 m;
           a frame where either block is not visible is counted as "unobservable", never as a decision.
Ground truth comes from the evaluation-only privileged recorder (object poses); it is never an input to the rule.
Inputs: the recorded COMMANDED 14-D actions (runtime-observable) and the M3 kinematics tool; the evaluation-only
episode outcome (summary.json) is used only to split successes from failures."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_m3_kin as K  # noqa: E402
import scale001_m3_runtime as RT  # noqa: E402

OUT = "/home/user/workspace/robot_policy/external/scale001/out"
BASE = [0.0, -0.65, 0.0, 0.707, 0.0, 0.0, 0.707]          # robot_base_pose recorded by the M3 sidecar (both arms)
TASKS = ("stack_blocks_three", "handover_block", "stamp_seal", "place_empty_cup", "turn_switch")


def episodes(task):
    return sorted(glob.glob(f"{OUT}/m1b2/b2_{task}_*/record/ep*_seed*") + glob.glob(f"{OUT}/m1b2b/b2b_{task}/record/ep*_seed*"))


def tcpfloor(out):
    kin = K.Kinematics(str(RT.URDF), BASE)
    res = {"floor_m": RT.BOUNDS["min_tcp_z_m"], "tasks": {}}
    for task in TASKS:
        rows = []
        for ep in episodes(task):
            st = [json.loads(l) for l in open(f"{ep}/steps.jsonl")]
            acts = [(s["step"], np.asarray(s["action"])) for s in st if "action" in s]
            summ = json.load(open(f"{ep}/summary.json")) if os.path.exists(f"{ep}/summary.json") else {}
            closes, zmin = [], {"left": 9.0, "right": 9.0}
            prev = None
            for step, a in acts[::1]:
                for side, sl, g in (("left", slice(0, 6), 6), ("right", slice(7, 13), 13)):
                    if step % 5 == 0 or (prev is not None and prev[g] > 0.5 >= a[g]):
                        z = float(kin.fk(side, a[sl])["tcp"][2, 3])
                        zmin[side] = min(zmin[side], z)
                        if prev is not None and prev[g] > 0.5 >= a[g]:
                            closes.append({"step": step, "side": side, "tcp_z": round(z, 4)})
                prev = a
            rows.append({"episode": os.path.relpath(ep, OUT), "success": summ.get("success_signal_seen"), "closings": closes,
                         "min_tcp_z": {k: round(v, 4) for k, v in zmin.items()}})
        cz = [c["tcp_z"] for r in rows for c in r["closings"]]
        res["tasks"][task] = {"episodes": len(rows), "closings": len(cz), "closing_tcp_z_min": min(cz) if cz else None, "closing_tcp_z_median": float(np.median(cz)) if cz else None,
                              "closings_below_floor": sum(z < RT.BOUNDS["min_tcp_z_m"] for z in cz),
                              "episodes_with_any_closing_below_floor": sum(any(c["tcp_z"] < RT.BOUNDS["min_tcp_z_m"] for c in r["closings"]) for r in rows),
                              "successes": sum(bool(r["success"]) for r in rows), "successes_with_closing_below_floor": sum(bool(r["success"]) and any(c["tcp_z"] < RT.BOUNDS["min_tcp_z_m"] for c in r["closings"]) for r in rows),
                              "rows": rows}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({t: {k: v for k, v in d.items() if k != "rows"} for t, d in res["tasks"].items()}, indent=1))


HEAD_K = np.array([[358.642181, 0, 160.0], [0, 358.642181, 120.0], [0, 0, 1]])
HSV = {"red": [((0, 115, 51), (12, 255, 255)), ((168, 115, 51), (180, 255, 255))], "green": [((45, 115, 51), (85, 255, 255))], "blue": [((100, 115, 51), (130, 255, 255))]}
COL = {"block1": "red", "block2": "green", "block3": "blue"}


def _quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _cam(pose):
    """sapien camera pose (x forward, y left, z up) -> world->OpenCV-camera rotation and camera centre."""
    Rw = _quat_R(pose[3:]) @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])     # columns: cv x, y, z axes in world
    return Rw.T, np.asarray(pose[:3])


def _blobs(img):
    import cv2
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    out = {}
    for c, rngs in HSV.items():
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in rngs:
            m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        n, lab, stats, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n > 1:
            i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            if stats[i, cv2.CC_STAT_AREA] >= 12:
                out[c] = {"u": float(cen[i][0]), "v": float(cen[i][1]), "w": int(stats[i, cv2.CC_STAT_WIDTH]), "h": int(stats[i, cv2.CC_STAT_HEIGHT]), "area": int(stats[i, cv2.CC_STAT_AREA])}
    return out


def _ray_z(Rc, C, u, v, z):
    d = Rc.T @ np.linalg.solve(HEAD_K, [u, v, 1.0])
    t = (z - C[2]) / d[2]
    return C + t * d


def _project(Rc, C, X):
    p = HEAD_K @ (Rc @ (np.asarray(X) - C))
    return p[:2] / p[2]


def blocks(out):
    import ast
    from PIL import Image
    eps = [e for e in episodes("stack_blocks_three")]
    pos_err, proj_err, rel, unobs, per_ep = [], [], {"tp": 0, "fp": 0, "tn": 0, "fn": 0}, 0, []
    for ep in eps:
        seed, epn = int(ep.rsplit("seed", 1)[1]), os.path.basename(ep).split("_")[0]
        pd = f"{os.path.dirname(os.path.dirname(ep))}/privileged"
        priv = glob.glob(f"{pd}/priv_stack_blocks_three_seed{seed}_{epn}.jsonl") or glob.glob(f"{pd}/priv_stack_blocks_three_seed{seed}.jsonl")   # B2b names carry the episode
        if not priv:
            continue
        rows = [json.loads(l) for l in open(priv[0])]
        hdr = rows[0]
        cams = hdr["cameras"] if isinstance(hdr["cameras"], dict) else ast.literal_eval(hdr["cameras"])
        ent = hdr["task_attribute_entities"] if isinstance(hdr["task_attribute_entities"], dict) else ast.literal_eval(hdr["task_attribute_entities"])
        Rc, C = _cam(cams["head_camera"]["pose_at_reset"])
        by_step = {int(r["step"]): r for r in rows[1:] if "step" in r and r.get("objects")}
        e_rel = {"frames": 0, "gt_on": 0, "decided": 0, "correct": 0, "series": []}
        for f in sorted(glob.glob(f"{ep}/frames_native/s*_head_camera.jpg")):
            step = int(os.path.basename(f)[1:5])
            r = by_step.get(step)
            if r is None:
                continue
            obj = r["objects"] if isinstance(r["objects"], dict) else ast.literal_eval(r["objects"])
            gt = {b: np.asarray(obj[ent[b]][:3]) for b in COL}
            bl = _blobs(np.asarray(Image.open(f).convert("RGB")))
            for b, c in COL.items():
                if c in bl and abs(gt[b][2] - 0.765) < 0.005:
                    est = _ray_z(Rc, C, bl[c]["u"], bl[c]["v"], 0.765)
                    pos_err.append(float(np.linalg.norm(est[:2] - gt[b][:2])))
                    proj_err.append(float(np.linalg.norm(_project(Rc, C, gt[b]) - [bl[c]["u"], bl[c]["v"]])))
            for top, bot in (("block2", "block1"), ("block3", "block2")):
                g_on = bool(np.linalg.norm(gt[top][:2] - gt[bot][:2]) < 0.025 and 0.04 <= gt[top][2] - gt[bot][2] <= 0.06)
                e_rel["frames"] += 1
                e_rel["gt_on"] += g_on
                ct, cb = bl.get(COL[top]), bl.get(COL[bot])
                if ct is None or cb is None:
                    unobs += 1
                    e_rel["series"].append([step, top, g_on, None])
                    continue
                p_on = abs(ct["u"] - cb["u"]) < 0.6 * cb["w"] and 0 < cb["v"] - ct["v"] < 1.6 * cb["h"]
                e_rel["series"].append([step, top, g_on, bool(p_on)])
                rel[("t" if p_on == g_on else "f") + ("p" if p_on else "n")] += 1
                e_rel["decided"] += 1
                e_rel["correct"] += p_on == g_on
        per_ep.append({"episode": os.path.relpath(ep, OUT), **e_rel})
    pe = np.array(pos_err)
    tp, fp, tn, fn = rel["tp"], rel["fp"], rel["tn"], rel["fn"]
    res = {"episodes": len(per_ep), "position_on_table": {"n": len(pe), "median_mm": round(1000 * float(np.median(pe)), 1), "p90_mm": round(1000 * float(np.percentile(pe, 90)), 1),
                                                          "max_mm": round(1000 * float(pe.max()), 1), "frac_within_10mm": round(float((pe < 0.01).mean()), 3), "frac_within_20mm": round(float((pe < 0.02).mean()), 3)},
           "projection_check_px": {"median": round(float(np.median(proj_err)), 2), "p90": round(float(np.percentile(proj_err, 90)), 2)},
           "relation": {**rel, "unobservable_frames": unobs, "precision": round(tp / (tp + fp), 3) if tp + fp else None, "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                        "specificity": round(tn / (tn + fp), 3) if tn + fp else None},
           "per_episode": per_ep}
    res["destroyed_events"] = destroyed(per_ep)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_episode"}, indent=1))


def destroyed(per_ep):
    """Event level: a relation that held (ground truth) in >= 2 consecutive frames and is later lost for good
    ("previous subgoal destroyed"; the final frames do not hold it). Detection = first frame at/after the loss where
    the image rule says "not on" in two consecutive decided frames; latency in steps. False alarm = the rule says
    "not on" in two consecutive decided frames while the ground truth holds."""
    ev, fa_eps, held_eps = [], 0, 0
    for e in per_ep:
        for top in ("block2", "block3"):
            ser = sorted([r for r in e["series"] if r[1] == top], key=lambda r: r[0])
            gt = [r[2] for r in ser]
            if not any(gt[i] and gt[i + 1] for i in range(len(gt) - 1)):
                continue
            held_eps += 1
            pr = [r[3] for r in ser]
            fa = any(gt[i] and gt[i + 1] and pr[i] is False and pr[i + 1] is False for i in range(len(ser) - 1))
            fa_eps += fa
            last_on = max(i for i, g in enumerate(gt) if g)
            if last_on == len(gt) - 1 or any(gt[last_on + 1:]):
                continue
            loss = ser[last_on + 1][0]
            det = next((ser[i + 1][0] for i in range(last_on + 1, len(ser) - 1) if pr[i] is False and pr[i + 1] is False), None)
            ev.append({"episode": e["episode"], "relation": f"{top} on its base", "lost_at_step": loss, "detected_at_step": det, "latency_steps": None if det is None else det - loss,
                       "decided_frames_after_loss": sum(p is not None for p in pr[last_on + 1:])})
    return {"events": ev, "detected": sum(x["detected_at_step"] is not None for x in ev), "n": len(ev),
            "relation_series_with_a_held_relation": held_eps, "series_with_false_alarm_while_held": fa_eps}


if __name__ == "__main__":
    if sys.argv[1:2] == ["tcpfloor"]:
        tcpfloor(sys.argv[2])
    elif sys.argv[1:2] == ["blocks"]:
        blocks(sys.argv[2])
    else:
        sys.exit(__doc__)
