# OS3 data inventory (CPU, turn 133). Every full-size head frame of the unarchived microwave development recordings, with the
# trusted door angle (evaluation reference only), its label and its visibility under the FROZEN OS1 occlusion condition
# (OS1 robot mask and oven region imported unchanged; visible share >= 0.5). No estimate is made here.
#   policy-venv python -B inventory.py <os1 dir> <out.json>
import sys, json, glob, os, re, collections; S = sys.argv[1]; sys.path.insert(0, S)
from os1_common import *
import estimator as EST
EST.load_params(S + "/params.json")
RUNS_ALL = RUNS + ["m4r1/os2_look1"]
rows = []
for R in RUNS_ALL:
    for ep in sorted(glob.glob(f"{O}/{R}/record/ep*_seed*")):
        seed = int(ep[-5:]); inp = inputs(ep); kin = Kinematics(URDF, inp["base"]); door, succ = reference(R, seed); last = max(door)
        fr = head_frames(ep); img0 = cv2.imread([f for f in fr if f[1] == "initial"][0][2]); shape = img0.shape[:2]
        rob0 = EST.robot_mask(kin, inp["K"], inp["E"], inp["state"][0], shape); ov = EST.oven_region(img0, rob0)
        sm = json.load(open(f"{ep}/summary.json")); views = sorted({re.sub(r".*_(\w+_camera)\.jpg", r"\1", p) for p in glob.glob(f"{ep}/frames_native/*.jpg")})
        for step, tag, p in fr:
            s = min(step, max(inp["state"])); a = door[min(max(step, 1), last)]; end = tag == "last"
            rob = EST.robot_mask(kin, inp["K"], inp["E"], inp["state"][s], shape)
            vis = float((ov["mask"] & ~rob).sum() / max(1, ov["mask"].sum())) if ov else None
            clear = None
            if ov:                                                     # door clear: oven box and the zone an opened door can occupy, robot mask dilated by 7 px
                x, y, w, h = ov["box"]; reg = np.zeros(shape, bool)
                reg[y:min(shape[0], int(y + h + EST.P["zone_depth"] * h)), max(0, int(x - EST.P["zone_side"] * w)):min(shape[1], int(x + w + EST.P["zone_side"] * w))] = True
                big = cv2.dilate(rob.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
                clear = float((reg & ~big).sum() / reg.sum())
            rows.append(dict(run=R.split("/")[-1], seed=seed, situation=sm["plan"]["situation"], step=step, tag=tag, angle=round(a, 4), label=label(a, end, succ),
                             end=end, success=succ, visible=None if vis is None else round(vis, 3), unobstructed=bool(vis is not None and vis >= EST.P["visible_min"]),
                             door_clear=None if clear is None else round(clear, 3), views=views))
assert all(r["views"] == ["head_camera", "left_camera", "right_camera"] for r in rows)
keys = ["run", "seed", "situation", "step", "tag", "angle", "label", "end", "success", "visible", "unobstructed", "door_clear"]
out = {"what": "every full-size head frame of the 48 unarchived microwave development episodes (k1A_score1_v1, k1A_score2_v2, k1A_score3_v3, os2_look1); trusted side: angle and label are evaluation references only",
       "views_per_frame": ["head_camera", "left_camera", "right_camera"], "columns": keys, "rows": [[r[k] for k in keys] for r in rows]}
open(sys.argv[2], "w").write(json.dumps(out, separators=(",", ":")) + "\n")
print(len(rows), "frames", file=sys.stderr)
