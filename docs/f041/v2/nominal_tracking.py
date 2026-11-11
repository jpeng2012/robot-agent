"""F041 Phase 5: nominal task-space tracking error from the preserved v2 E1/E2 traces (read-only).
TE(step) = distance of the hand from the phase's reference line: from the hand position before the phase's first action
to the phase's final hand position (for hold phases, distance from the start position)."""
import json, collections
import numpy as np
HOLD = {"close", "open", "settle"}
FREE = {"lateral", "transit"}
rows = collections.defaultdict(list); atlim = collections.defaultdict(list)
for s in (0, 13, 15, 1, 2, 3):
    tr = json.load(open(f"traces/f041_drawer_v2/{'e1' if s == 0 else 'e2'}/seed_{s}.json"))["trace"]
    phases = [k for k, _ in __import__("itertools").groupby(t["phase"] for t in tr)]
    i = 0
    prev = None
    for ph in phases:
        seg = []
        while i < len(tr) and tr[i]["phase"] == ph:
            seg.append(tr[i]); i += 1
        p0 = np.array(prev["eef"] if prev else seg[0]["eef"]); p1 = np.array(seg[-1]["eef"])
        for t in seg:
            p = np.array(t["eef"])
            if ph in HOLD or np.linalg.norm(p1 - p0) < 1e-6:
                te = float(np.linalg.norm(p - p0))
            else:
                d = p1 - p0; u = np.clip((p - p0) @ d / (d @ d), 0, 1); te = float(np.linalg.norm(p - p0 - u * d))
            g = "free" if ph in FREE else ("hold" if ph in HOLD else "near")
            rows[g].append(te)
            if t["joint_margin"] < 0.05:
                atlim[g].append(te)
        prev = seg[-1]
out = {g: {"n": len(v), "max_m": max(v), "p99_m": float(np.percentile(v, 99))} for g, v in rows.items()}
out_lim = {g: {"n": len(v), "max_m": max(v)} for g, v in atlim.items()}
print("all steps", json.dumps(out)); print("steps with min joint margin < 0.05 rad", json.dumps(out_lim))
json.dump({"all": out, "joint_margin_below_0.05": out_lim}, open("traces/f041_drawer_v2/nominal_tracking.json", "w"), indent=1)
