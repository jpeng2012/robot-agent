# OS1 evaluation. Reads the evaluation scenes ONCE, after estimator.py and params.json were hashed and committed.
import sys, hashlib, collections; S = sys.argv[1]; sys.path.insert(0, S)
from os1_common import *
import estimator as EST
EST.load_params(S + "/params.json"); T = EST.P["baseline_t"]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
out = dict(hashes={f: sha(f"{S}/{f}") for f in ("estimator.py", "params.json", "os1_common.py")}, cases=[], supplementary=[])
for R, ep, seed in episodes(EVAL):
    inp = inputs(ep); kin = Kinematics(URDF, inp["base"]); fr = head_frames(ep); img0 = cv2.imread([f for f in fr if f[1] == "initial"][0][2])
    door, succ = reference(R, seed); last = max(door)                       # trusted reference, used for labels only
    reclosure = (not succ) and max(door.values()) > 0.5 and door[last] < 0.3
    for step, tag, p in fr:
        if tag in ("initial", "grip") or "handback" in tag: continue
        s = min(step, max(inp["state"])); end = tag == "last"
        r = EST.estimate(img0, cv2.imread(p), inp["K"], inp["E"], kin, inp["state"][0], inp["state"][s])
        ht = hand_travel(inp, kin, s); ang = door[min(max(step, 1), last)]
        row = dict(seed=seed, run=R[-2:], step=step, angle=round(ang, 4), label=label(ang, end, succ), success=succ, reclosure=reclosure,
                   answer=(r["value"] or {}).get("quantity"), reliability=r["reliability"], reason=r["reason"], evidence=r["evidence"],
                   baseline_signal=round(ht, 4), baseline_open=bool(ht >= T))
        (out["cases"] if end else out["supplementary"]).append(row)
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("cases", len(out["cases"]), "supplementary", len(out["supplementary"]), file=sys.stderr)
