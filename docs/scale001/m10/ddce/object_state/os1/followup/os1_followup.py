# OS1 follow-up (turn 130): corrections and descriptive checks from existing development recordings. CPU.
# Does not touch estimator.py, params.json, the gates or results.json. Privileged angle = trusted reference only.
import sys, collections; S = sys.argv[1]; sys.path.insert(0, S)
from os1_common import *
def acting(inp):
    """Arm named in the instruction, else the arm whose gripper closes first (robot state only)."""
    t = inp["instruction"]
    if "left arm" in t: return "left", "named"
    if "right arm" in t: return "right", "named"
    for s in sorted(inp["state"]):
        st = inp["state"][s]
        if st[6] < 0.5: return "left", "first to close"
        if st[13] < 0.5: return "right", "first to close"
    return "left", "never closed"
def travel(inp, kin, side, step):
    o = 0 if side == "left" else 7; p0 = None; val = 0.0
    for s in sorted(k for k in inp["state"] if k <= step):
        st = inp["state"][s]
        if st[o + 6] < 0.5:
            p = kin.fk(side, np.asarray(st[o:o + 6], float))["tcp"][:3, 3]
            if p0 is None: p0 = p
            val = float(np.linalg.norm(p - p0))
    return val
def rank(a): return np.argsort(np.argsort(a)).astype(float)
def auc(score, lab):
    r = rank(score) + 1; n1 = lab.sum(); n0 = len(lab) - n1
    return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
out = {}; eps = []; cal = []; free = []
for R, ep, seed in episodes(CAL + EVAL):
    inp = inputs(ep); kin = Kinematics(URDF, inp["base"]); door, succ = reference(R, seed); last = max(door)
    side, how = acting(inp); old = "left" if "left arm" in inp["instruction"] else "right"
    smax = max(inp["state"]); end_sig = travel(inp, kin, side, smax)
    # largest travel while closed (the turn-128 measure), corrected arm
    o = 0 if side == "left" else 7; p0 = None; mx = 0.0
    for s in sorted(inp["state"]):
        st = inp["state"][s]
        if st[o + 6] < 0.5:
            p = kin.fk(side, np.asarray(st[o:o + 6], float))["tcp"][:3, 3]
            if p0 is None: p0 = p
            mx = max(mx, float(np.linalg.norm(p - p0)))
    eps.append(dict(seed=seed, run=R[-2:], side=side, how=how, old_side=old, success=succ, end_angle=door[last], sig_end=end_sig, sig_max=mx, cal=seed in CAL))
    if seed in CAL:
        for step, tag, p in head_frames(ep):
            if tag in ("initial", "grip") or "handback" in tag: continue
            s = min(step, smax); cal.append((travel(inp, kin, side, s), label(door[min(max(step, 1), last)], tag == "last", succ) == "open_enough"))
    # door motion while both grippers are open and the door is not closed: does it move by itself over the next 50 steps?
    ks = sorted(k for k in inp["state"] if k in door and k + 50 in door and k + 50 <= smax)
    for k in ks[::10]:
        if door[k] > 0.10 and all(inp["state"][j][6] > 0.5 and inp["state"][j][13] > 0.5 for j in range(k, k + 51) if j in inp["state"]):
            free.append((seed, R[-2:], k, door[k], door[k + 50] - door[k]))
out["arm_rule"] = dict(collections.Counter((e["old_side"], e["side"], e["how"]) for e in eps).most_common()) if False else [[list(k), v] for k, v in collections.Counter((e["old_side"], e["side"], e["how"]) for e in eps).items()]
lab = np.array([e["success"] for e in eps])
out["turn128_probe1_corrected"] = dict(auc_sig_max=round(auc(np.array([e["sig_max"] for e in eps]), lab), 3), auc_sig_end=round(auc(np.array([e["sig_end"] for e in eps]), lab), 3))
sig = np.array([c[0] for c in cal]); cl = np.array([c[1] for c in cal])
t = -max(((bal_acc(sig >= x, cl), -x) for x in sorted(set(sig.tolist()))))[1]
ev = [e for e in eps if not e["cal"]]; pr = np.array([e["sig_end"] >= t for e in ev]); tr = np.array([e["success"] for e in ev])
out["os1_baseline_corrected"] = dict(threshold_m=round(t, 4), calibration_balanced_accuracy=round(bal_acc(sig >= t, cl), 3), eval_balanced_accuracy=round(bal_acc(pr, tr), 3),
                                    tp=int((pr & tr).sum()), fp=int((pr & ~tr).sum()), fn=int((~pr & tr).sum()), tn=int((~pr & ~tr).sum()),
                                    reclosure_called_open=[(e["seed"], e["run"]) for e, p_ in zip(ev, pr) if p_ and (e["seed"], e["run"]) in {(15001, "v3"), (15017, "v1"), (15017, "v2"), (15019, "v1"), (15019, "v2")}])
d = np.array([f[4] for f in free]) if free else np.zeros(0)
out["door_with_both_grippers_open"] = dict(windows=len(free), episodes=len({(f[0], f[1]) for f in free}), abs_change_median=round(float(np.median(np.abs(d))), 4) if len(d) else None,
                                           share_within_0p02=round(float((np.abs(d) <= 0.02).mean()), 3) if len(d) else None, share_closing_more_than_0p05=round(float((d < -0.05).mean()), 3) if len(d) else None,
                                           share_opening_more_than_0p05=round(float((d > 0.05).mean()), 3) if len(d) else None, largest_drop=round(float(d.min()), 3) if len(d) else None)
out["episodes"] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()} for e in eps]
json.dump(out, open(sys.argv[2], "w"), indent=1)
for k in ("arm_rule", "turn128_probe1_corrected", "os1_baseline_corrected", "door_with_both_grippers_open"): print(k, json.dumps(out[k]), file=sys.stderr)
