# OS1 shared loaders. CAL scenes only unless the caller is the evaluation script.
import json, glob, os, re, sys, numpy as np, cv2
sys.path.insert(0, ".")
from scale001_m3_kin import Kinematics
O = "../external/scale001/out"; URDF = "../external/scale001/m3/robot/arx5_description_isaac.urdf"
RUNS = ["m4r1/k1A_score1_v1", "m4r1/k1A_score2_v2", "m4r1/k1A_score3_v3"]
CAL = [15002, 15003, 15007, 15009]; EVAL = [15001, 15011, 15012, 15014, 15015, 15016, 15017, 15019]
def episodes(scenes):
    for R in RUNS:
        for ep in sorted(glob.glob(f"{O}/{R}/record/ep*_seed*")):
            seed = int(ep[-5:])
            if seed in scenes: yield R, ep, seed
def inputs(ep):
    """Deployable inputs of one episode: instruction, situation, calibration, base pose, per-step robot state."""
    sm = json.load(open(f"{ep}/summary.json")); sit = sm["plan"]["situation"]
    t = np.load(f"{O}/m10k1/agent_A/{sit}/trigger_obs.npz", allow_pickle=True)
    h = np.load(f"{O}/m10k1/agent_A/{sit}/history.npz", allow_pickle=True)
    state = {}
    for l in open(f"{ep}/steps.jsonl"):
        j = json.loads(l); state[j["step"]] = j["state"]
    return dict(instruction=sm["instruction"], K=np.asarray(t["cameras/head_camera/K"], float), E=np.asarray(t["cameras/head_camera/E"], float),
                base=np.asarray(h["robot/base_pose"], float), state=state)
def head_frames(ep):
    """[(step, tag, path)] of the full-size head-camera files (amendment 1). tag: initial, last, pred, grip, ..."""
    out = []
    for p in sorted(glob.glob(f"{ep}/frames_native/s*_head_camera.jpg")):
        m = re.match(r"s(\d+)_(.*)_head_camera.jpg", os.path.basename(p)); st, tag = int(m.group(1)), m.group(2)
        out.append((st, "initial" if (st == 0 and tag == "pred") else tag, p))
    return out
def reference(R, seed):
    """TRUSTED EVALUATION REFERENCE ONLY. {step: angle}, success flag."""
    door, succ = {}, False
    for l in open(glob.glob(f"{O}/{R}/privileged/priv_open_microwave_seed{seed}_ep*.jsonl")[0]):
        j = json.loads(l)
        if "step" in j: door[j["step"]] = j["articulations"]["044_microwave"]["qpos"][0]; succ = succ or bool(j["is_success"])
    return door, succ
def label(angle, end=False, success=False):
    if (end and success) or (not end and angle >= 0.93): return "open_enough"
    return "closed" if angle < 0.10 else "partially_open"
def hand_travel(inp, kin, step):
    """Robot-state baseline signal (protocol): travel of the acting hand since its gripper first closed; value at
    `step` if closed there, else at the last closed step; 0 if it never closed."""
    side = "left" if "left arm" in inp["instruction"] else "right"; o = 0 if side == "left" else 7
    p0 = None; val = 0.0
    for s in sorted(k for k in inp["state"] if k <= step):
        st = inp["state"][s]
        if st[o + 6] < 0.5:
            p = kin.fk(side, np.asarray(st[o:o + 6], float))["tcp"][:3, 3]
            if p0 is None: p0 = p
            val = float(np.linalg.norm(p - p0))
    return val
def bal_acc(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    if truth.sum() == 0 or (~truth).sum() == 0: return None
    return float(((pred & truth).sum() / truth.sum() + (~pred & ~truth).sum() / (~truth).sum()) / 2)
