"""ATT4-P2B attempt 2: descriptive measurements after the run (CPU; reads out/att4_p2b_r2, writes p2b_measured.json). Truth is used here only; no verdict reads this file.

Holder and roomy scenes, every trial that moved: the simulator's own hand shapes at their RECORDED poses, and the cube at its recorded pose, against the true holder at its
recorded place, at every control step; the holder's movement is counted after the settling steps. All narrow trials: how far each finger stood from the commanded opening before it closed, from five control steps after it first came within 3 mm (before that it is still narrowing)."""
import json

import numpy as np

import p2b_r2 as A


def main():
    B, V = A.B, A.V
    out = []
    with A.amended():
        import p2b_scenes as S
        real = S.Real()
        H = real.hand
        for j in B.jobs():
            got = V.paths(B.OUT, j["job"])[0]
            scene = {x["scene"]["seed"]: x["scene"] for x in j["scenes"]}
            for r in B.rows_of(j["job"]):
                if r["record"] != "trial" or r["path"] not in got or not r["steps"]:
                    continue
                (z, st), s, x = got[r["path"]], scene[r["seed"]], {"path": r["path"]}
                W, t = np.array(st["world_to_skill"]["R"]), np.array(st["world_to_skill"]["t"])
                if S.HOLDER in st["objects"]:
                    h, c = st["objects"].index(S.HOLDER), st["objects"].index(S.TARGET)
                    p, R = W @ z["object_pos"][0, h] + t, W @ z["object_mat"][0, h].reshape(3, 3)
                    nb = H.neighbours(S.walls(s["pocket_m"], S.HOLDER_H / 2, (p[0], p[1], float(np.arctan2(R[1, 0], R[0, 0])))))
                    low = {"palm": 1e9, "finger": 1e9, "cube": 1e9}
                    for k in range(len(z["sim_time"])):
                        for a, i in enumerate(H.hand_ids):
                            H._put(i, W @ z["hand_geom_pos"][k, a] + t, W @ z["hand_geom_mat"][k, a].reshape(3, 3))
                            q = "palm" if a == 0 else "finger"
                            low[q] = min([low[q], *(H._dist(i, n) for _, n in nb)])
                        g = H._solid(0, ("box", S.ST.HALF[S.TARGET], S.ST.HALF_H[S.TARGET]), W @ z["object_pos"][k, c] + t, W @ z["object_mat"][k, c].reshape(3, 3))
                        low["cube"] = min([low["cube"], *(H._dist(g, n) for _, n in nb)])
                    x["true_clearance_mm"] = {k: round(1000 * v, 2) for k, v in low.items()}
                    x["holder_moved_mm"] = round(1000 * float(np.linalg.norm(z["object_pos"][V.SETTLE - 1:, h] - z["object_pos"][V.SETTLE - 1, h], axis=1).max()), 3)
                w = z["w_limit_m"]
                if len(m := np.nonzero(np.isfinite(w) & (w < 0.0399))[0]):
                    close = np.nonzero(z["action"][:, 6] > 0)[0]
                    keep = [k for k in m if not len(close) or k < close[0]]
                    f = 1000 * (np.abs(z["qpos_finger"][keep]) - w[keep][:, None])
                    settled = np.nonzero((np.abs(f) < 3).all(1))[0]
                    if len(settled) and len(f) > settled[0] + 5:
                        x["opening_error_before_closing_mm"] = [round(float(f[settled[0] + 5:].min()), 2), round(float(f[settled[0] + 5:].max()), 2)]
                out.append(x)
    (A.HERE / "p2b_measured.json").write_text(json.dumps({"schema": "att4.p2b.r2.measured.v1", "note": "descriptive; no verdict reads it", "trials": out}, indent=1) + "\n")
    return out


if __name__ == "__main__":
    for x in main():
        print(x)
