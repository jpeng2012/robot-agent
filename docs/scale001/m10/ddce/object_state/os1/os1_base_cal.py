import sys; S = "/tmp/claude-1000/s/557793888939/scratchpad"; sys.path.insert(0, S)
from os1_common import *
import estimator as EST
EST.load_params(S + "/params.json")
sig, lab, rows = [], [], []
for R, ep, seed in episodes(CAL):
    inp = inputs(ep); kin = Kinematics(URDF, inp["base"]); door, succ = reference(R, seed); last = max(door)
    fr = head_frames(ep); img0 = cv2.imread([f for f in fr if f[1] == "initial"][0][2])
    for step, tag, p in fr:
        if tag in ("initial", "grip") or "handback" in tag: continue
        s = min(step, max(inp["state"])); end = tag == "last"; l = label(door[min(max(step, 1), last)], end, succ)
        sig.append(hand_travel(inp, kin, s)); lab.append(l == "open_enough")
        r = EST.estimate(img0, cv2.imread(p), inp["K"], inp["E"], kin, inp["state"][0], inp["state"][s])
        rows.append((l, (r["value"] or {}).get("quantity") or r["reason"], end))
sig, lab = np.array(sig), np.array(lab)
best = max(((bal_acc(sig >= t, lab), -t) for t in sorted(set(sig.tolist()))))
print("baseline threshold", -best[1], "calibration balanced accuracy", round(best[0], 3), "frames", len(sig), "open", int(lab.sum()), file=sys.stderr)
import collections
print("estimator on calibration frames (all):", collections.Counter((a, b) for a, b, e in rows), file=sys.stderr)
print("estimator on calibration end frames:", collections.Counter((a, b) for a, b, e in rows if e), file=sys.stderr)
q = json.load(open(S + "/params.json")); q["baseline_t"] = -best[1]; json.dump(q, open(S + "/params.json", "w"), indent=1)
