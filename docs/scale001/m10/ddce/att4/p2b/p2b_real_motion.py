"""ATT4-P2B: do the verifier's stage rules accept REAL finished carries, and reject real failures? (CPU; reads the archived paths of ATT4-P1 and P2A, writes
p2b_real_motion.json.) The stand-in kitchen cannot answer that: it has no contact physics."""
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2b_evidence as EV  # noqa: E402
import p2b_verify as V  # noqa: E402

ROOT = HERE.parents[5]


def main():
    import p1_actions as AC
    out = {}
    for run in ("att4_p1", "att4_p2a"):
        c, least, slip, why = collections.Counter(), [], [], collections.Counter()
        for f in sorted((ROOT / "out" / run / "paths").glob("w*_index.jsonl")):
            got, bad = V.paths(ROOT / "out" / run, f.name[:3])
            c["index problems"] += len(bad)
            for label, (z, st) in got.items():
                c["paths"] += 1
                c["column problems"] += len([b for b in EV.columns(z, st) if "set-up" not in b and "clock" not in b and "unknown object" not in b])      # these runs had other set-ups, and several resets in one path
                t = np.asarray(z["sim_time"])
                for k in range(1, len(t)):                              # the gripper's driver, from every step to the next
                    if abs(t[k] - t[k - 1] - EV.STEP_S) < 1e-6:
                        a, w, g = float(z["action"][k][6]), float(z["w_limit_m"][k]), z["gripper_cmd"][k - 1]
                        n = AC.Limiter(w).drive(g, [a]) if math.isfinite(w) else np.clip(g + np.array([-1.0, 1.0]) * AC.SPEED * np.sign(a), -1.0, 1.0)
                        c["driver steps"] += 1
                        c["driver mismatches"] += bool(np.abs(n - z["gripper_cmd"][k]).max() > 1e-6)
                if label.startswith("m|episode"):                       # several moves of several plans under one label
                    continue
                W, t0, names = np.array(st["world_to_skill"]["R"]), np.array(st["world_to_skill"]["t"]), st["objects"]
                P, task = z["object_pos"] @ W.T + t0, np.nonzero(z["phase"] != "reset")[0]
                both, touch = V.contacts(z, st)
                for s in V.segments({q: z[q][task] for q in ("active", "skill")}) if len(task) else []:
                    s = task[s]
                    if int(z["active"][s[0]]) < 0 or not (z["skill"][s] == "place").any():
                        c["no placement tried"] += 1
                        continue
                    w = np.unique(z["w_limit_m"][s][np.isfinite(z["w_limit_m"][s])])
                    m = V._move(z, st, P, W, both, touch, s, float(w[0]) if len(w) == 1 else None)
                    i = int(z["active"][s[0]])
                    up = abs(P[s[-1], i, 2] - P[s[0], i, 2]) < 0.005 and np.hypot(*(P[s[-1], i, :2] - P[s[0], i, :2])) > 0.05 and not touch[i, s[-1]]       # carried away, standing, let go: judged without contacts or hand
                    c[f"{'finished' if up else 'not finished'}, {'accepted' if m['whole'] else 'rejected'}"] += 1
                    if up:
                        least.append(m["least_opening_before_closing_mm"] if not len(w) else None)
                        slip.append(m["slipped_mm"])
                        if not m["whole"]:
                            why[f"{label}: {[k for k in ('opening_ok', 'released') if not m[k]]} held {m['grasp_frames']} lifted {m['lifted_mm']} carried {m['carried_mm']} of {m['moved_mm']} slipped {m['slipped_mm']} grasps {m['grasps']}"] += 1
        x = [v for v in least if v is not None]
        out[run] = {**c, "least_open_finger_mm": min(x, default=None), "largest_slip_of_a_finished_carry_mm": max(v for v in slip if v is not None), "finished_but_rejected": dict(why)}
        print(run, json.dumps(out[run], indent=1))
    (HERE / "p2b_real_motion.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
