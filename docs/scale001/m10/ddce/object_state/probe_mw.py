# One pre-stated observability probe, run once, nothing tuned. CPU, numpy + cv2 only. Development seeds 15000-15019 only.
# Question: do the legitimate inputs (camera frames, robot state) at a step carry the door angle of that step,
# for a scene not seen before? Method: 1-nearest-neighbour lookup (no fitted parameters), leave-one-seed-out.
import cv2, json, glob, os, sys, numpy as np
RUNS = ["m4r1/k1A_score1_v1", "m4r1/k1A_score2_v2", "m4r1/k1A_score3_v3"]
STEPS = [200, 400, 600, 800, 1000, 1200]
def small(p):
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(im, (40, 30), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0
rows = []
for R in RUNS:
    for ep in sorted(glob.glob(f"{R}/record/ep*_seed*")):
        seed = int(ep[-5:]); assert 15000 <= seed <= 15019
        pf = glob.glob(f"{R}/privileged/priv_open_microwave_seed{seed}_ep*.jsonl")[0]
        door, succ = {}, {}
        for l in open(pf):
            j = json.loads(l)
            if "step" in j: door[j["step"]] = j["articulations"]["044_microwave"]["qpos"][0]; succ[j["step"]] = bool(j["is_success"])
        state = {}
        for l in open(f"{ep}/steps.jsonl"):
            j = json.loads(l); state[j["step"]] = j["state"]
        last = max(door)
        h0 = small(f"{ep}/frames/s0000_initial_head_camera.jpg")
        for s in STEPS:
            f = {c: f"{ep}/frames/s{s:04d}_{c}_camera.jpg" for c in ("head", "left", "right")}
            if not all(os.path.exists(x) for x in f.values()) or min(s, last) not in door: continue
            ss = min(s, last)
            rows.append(dict(run=R, seed=seed, step=s, door=door[ss], succ=any(succ[k] for k in succ if k <= ss),
                             head=small(f["head"]) - h0, wrist=np.concatenate([small(f["left"]), small(f["right"])]),
                             prop=np.asarray(state[min(ss, max(state))], np.float32)))
y = np.array([r["door"] for r in rows]); seeds = np.array([r["seed"] for r in rows])
print("samples", len(rows), "episodes", len({(r["run"], r["seed"]) for r in rows}), "seeds", sorted(set(seeds.tolist())), file=sys.stderr)
print("door angle rad: min %.2f median %.2f max %.2f; share above 0.5 rad %.2f" % (y.min(), np.median(y), y.max(), (y > 0.5).mean()), file=sys.stderr)
def rank(a): return np.argsort(np.argsort(a)).astype(float)
def probe(name, X, z=False):
    pred = np.zeros_like(y)
    for sd in set(seeds.tolist()):
        te = seeds == sd; A, B = X[~te], X[te]
        if z:
            m, sdv = A.mean(0), A.std(0) + 1e-6; A, B = (A - m) / sdv, (B - m) / sdv
        d = ((B[:, None, :] - A[None, :, :]) ** 2).sum(-1)
        pred[te] = y[~te][d.argmin(1)]
    mae = np.abs(pred - y).mean(); rho = np.corrcoef(rank(pred), rank(y))[0, 1]
    acc = ((pred > 0.5) == (y > 0.5)).mean()
    print(f"{name:28s} MAE {mae:.3f} rad  rank corr {rho:.2f}  open>0.5 rad agreement {acc:.2f}", file=sys.stderr)
    return dict(mae=float(mae), rho=float(rho), acc=float(acc))
out = {"n": len(rows), "constant": dict(mae=float(np.abs(y - np.median(y)).mean()), acc=float(max((y > 0.5).mean(), 1 - (y > 0.5).mean())))}
print("constant (median) baseline     MAE %.3f rad  majority agreement %.2f" % (out["constant"]["mae"], out["constant"]["acc"]), file=sys.stderr)
out["robot_state"] = probe("robot state (14)", np.stack([r["prop"] for r in rows]), z=True)
out["head_diff"] = probe("head camera, change from start", np.stack([r["head"] for r in rows]))
out["wrists"] = probe("two wrist cameras", np.stack([r["wrist"] for r in rows]))
out["head_plus_state"] = probe("head change + robot state", np.hstack([np.stack([r["head"] for r in rows]), np.stack([r["prop"] for r in rows]) / 10]))
json.dump(out, open(sys.argv[1], "w"), indent=1)
