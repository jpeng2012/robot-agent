# Second pre-stated probe, run once, nothing tuned. CPU. Development seeds 15000-15019 only.
# Signal from robot state alone (existing kinematics, no image): distance the acting hand has moved since its
# gripper first closed, counted only while the gripper is still closed. Reference: privileged door angle.
import json, glob, sys, numpy as np
sys.path.insert(0, ".")
from scale001_m3_kin import Kinematics
O = "../external/scale001/out"; URDF = "../external/scale001/m3/robot/arx5_description_isaac.urdf"
RUNS = ["m4r1/k1A_score1_v1", "m4r1/k1A_score2_v2", "m4r1/k1A_score3_v3"]
def rank(a): return np.argsort(np.argsort(a)).astype(float)
def auc(score, lab):
    r = rank(score) + 1; n1 = lab.sum(); n0 = len(lab) - n1
    return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None
S_all, D_all, eps = [], [], []
for R in RUNS:
    for ep in sorted(glob.glob(f"{O}/{R}/record/ep*_seed*")):
        seed = int(ep[-5:]); assert 15000 <= seed <= 15019
        sm = json.load(open(f"{ep}/summary.json")); side = "left" if "left arm" in sm["instruction"] else "right"
        h = np.load(f"{O}/m10k1/agent_A/{sm['plan']['situation']}/history.npz", allow_pickle=True)
        kin = Kinematics(URDF, h["robot/base_pose"]); o = 0 if side == "left" else 7
        door, succ = {}, False
        for l in open(glob.glob(f"{O}/{R}/privileged/priv_open_microwave_seed{seed}_ep*.jsonl")[0]):
            j = json.loads(l)
            if "step" in j: door[j["step"]] = j["articulations"]["044_microwave"]["qpos"][0]; succ = succ or bool(j["is_success"])
        p0 = None; sig = {}; lost = 0
        for l in open(f"{ep}/steps.jsonl"):
            j = json.loads(l); st = j["state"]; closed = st[o + 6] < 0.5
            if p0 is None and not closed: continue
            p = np.asarray(kin.fk(side, np.asarray(st[o:o + 6], float))["tcp"], float)
            p = p[:3, 3] if p.ndim == 2 else p[:3]
            if p0 is None: p0 = p
            if closed: sig[j["step"]] = float(np.linalg.norm(p - p0))
            else: lost += 1
        ks = [k for k in sig if k in door]
        S_all += [sig[k] for k in ks]; D_all += [door[k] for k in ks]
        last = max(door)
        eps.append(dict(run=R[-2:], seed=seed, success=succ, door_end=door[last], door_max=max(door.values()),
                        sig_max=max(sig.values()) if sig else 0.0, sig_end=sig.get(max(sig), 0.0) if sig else 0.0,
                        closed_at_end=bool(sig) and max(sig) >= last - 1, steps_open_gripper_after_first_close=lost))
S_all, D_all = np.array(S_all), np.array(D_all)
print("steps with closed gripper", len(S_all), " rank corr(hand travel, door angle) %.2f" % np.corrcoef(rank(S_all), rank(D_all))[0, 1], file=sys.stderr)
lab = np.array([e["success"] for e in eps])
print("episodes", len(eps), "successes", int(lab.sum()), file=sys.stderr)
for k in ("sig_max", "sig_end"):
    print(f"AUC of {k} for official success: {auc(np.array([e[k] for e in eps]), lab):.2f}", file=sys.stderr)
dm = np.array([e["door_max"] for e in eps]); de = np.array([e["door_end"] for e in eps]); sx = np.array([e["sig_max"] for e in eps])
print("rank corr(max hand travel, max door angle) per episode %.2f" % np.corrcoef(rank(sx), rank(dm))[0, 1], file=sys.stderr)
print("failed episodes where the door had been above 0.5 rad and ended below 0.3 rad:", int(((~lab) & (dm > 0.5) & (de < 0.3)).sum()), "of", int((~lab).sum()), file=sys.stderr)
print("failed episodes with max hand travel above the median of successes:", int(((~lab) & (sx > np.median(sx[lab]))).sum()), "of", int((~lab).sum()), file=sys.stderr)
json.dump(dict(n_steps=len(S_all), episodes=eps), open(sys.argv[1], "w"), indent=1)
