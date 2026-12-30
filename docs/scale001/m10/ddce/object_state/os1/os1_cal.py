# Calibration-scene work only. Never reads an evaluation scene.
import sys; S = "/tmp/claude-1000/s/557793888939/scratchpad"; sys.path.insert(0, S)
from os1_common import *
import estimator as EST
EST.load_params(S + "/params.json")
rows = []; tiles = []
for R, ep, seed in episodes(CAL):
    inp = inputs(ep); kin = Kinematics(URDF, inp["base"]); door, succ = reference(R, seed); last = max(door)
    fr = head_frames(ep); img0 = cv2.imread([f for f in fr if f[1] == "initial"][0][2]); st0 = inp["state"][0]
    for step, tag, p in fr:
        if tag == "initial" or "handback" in tag or tag == "grip": continue
        s = min(step, max(inp["state"])); end = tag == "last"
        r = EST.estimate(img0, cv2.imread(p), inp["K"], inp["E"], kin, st0, inp["state"][s], debug=True)
        a = door.get(min(max(step, 1), last)); lab = label(a, end, succ)
        rows.append(dict(seed=seed, run=R[-2:], step=step, tag=tag, angle=a, label=lab, pred=(r["value"] or {}).get("quantity"), reason=r["reason"], **r["evidence"]))
        if len(sys.argv) > 1 and R.endswith(sys.argv[1]) and (step % 200 == 0 or tag == "last"):
            im = cv2.imread(p).copy(); d = r.get("debug")
            if d is not None:
                im[d["rob"]] = (0.5 * im[d["rob"]] + 0.5 * np.array([255, 0, 0])).astype(np.uint8); im[d["new"]] = (0, 0, 255)
                x, y, w, h = r["evidence"]["oven_box"]; cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 0), 1)
            im = cv2.resize(im, (480, 360), interpolation=cv2.INTER_NEAREST)
            cv2.putText(im, f"{seed} s{step} a={a:.2f} r={r['evidence'].get('reach')} v={r['evidence'].get('visible_share')}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 120, 0), 1); tiles.append(im)
json.dump(rows, open(S + "/os1_cal_rows.json", "w"))
if tiles:
    tiles = tiles[:20]; 
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(S + "/os1_cal_dbg.png", np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
import collections
print("frames", len(rows), collections.Counter(r["label"] for r in rows), file=sys.stderr)
for lab in ("closed", "partially_open", "open_enough"):
    x = [r for r in rows if r["label"] == lab and r["reason"] != "not_found"]
    v = np.array([r["reach"] for r in x if r["visible_share"] >= 0.5])
    print(lab, "n", len(x), "visible>=0.5:", len(v), "reach quartiles", np.round(np.percentile(v, [0, 25, 50, 75, 100]), 2) if len(v) else None, file=sys.stderr)
for r in rows:
    if r["tag"] == "last": print(r["seed"], r["run"], r["step"], round(r["angle"], 2), r["label"], "->", r["pred"], r["reason"], r.get("reach"), r.get("visible_share"), file=sys.stderr)
