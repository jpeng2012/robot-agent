"""ATT4-P1: what contract A's planning side would do on the seven clearance refusals (CPU; archived estimates; the
joint margin is NOT evaluated here, so a plan below is geometric only). Uses the bench's own `Openings` class.

  python p1_cases.py"""
import json
import math
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p0_analysis"), str(HERE.parent / "hand_model")]
import aperture_sweep as SW  # noqa: E402
import p1_bench as BN  # noqa: E402
import p1b_opportunity as O  # noqa: E402

SIDES = (0.010, 0.007)


def model(case, half_h):
    import numpy as np
    import p1_kin as Q
    import v2_f047_worker as F
    from v2_f039_bench import _cand
    from v2_f046_worker import BODY_GAP_M, FINGER_REACH_M, HAND_HALF_M

    class M:
        def __init__(s):
            s.st = [(*x[:3], 0) for x in case["st"]]
            s.n, s.rad, s.objs = len(s.st), case["rad"], [n if n != "extra" else "cookie_dough" for n in case["names"]]
            s.rest_z = [0.8 + half_h[n] for n in s.objs]
            s._f052, s.nodes = types.SimpleNamespace(obstacles=case["obstacles"]), 0
            ca = Q.CLOSING_ANGLE
            s.sim = types.SimpleNamespace(R_down=Q.R_DOWN, closing_angle=ca, close_hand=Q.R_DOWN.T @ np.array([math.cos(ca), math.sin(ca), 0]))
            s.cands = [[_cand("yaw", math.radians(a)) for a in ((0, 60, 120, 30, 90, 150) if c else (0, 90))] for c in case["cylinder"]]

        def _hand(s, *a):
            return F.Model._hand(s, *a)

        def clear(s, i, centre, u, st):
            if not F.Model.clear(s, i, centre, u, st):
                return False
            v = np.array([-u[1], u[0]])
            for x, y, r in case["obstacles"]:
                d = np.array([x, y]) - np.asarray(centre[:2])
                if np.linalg.norm(d) < s.rad[i] + r + BODY_GAP_M or (abs(d @ u) < FINGER_REACH_M + r and abs(d @ v) < HAND_HALF_M + r):
                    return False
            return True

        def margin(s, *a):
            return 1.0

        def option(s, i, st, tgt, checked=True):
            return F.Model.option(s, i, st, tgt, checked)
    return M()


def main():
    from hm_study import HALF_H
    out = []
    for lab, key, case in SW.load():
        if lab not in ("D04", "D07", "D08", "D09", "D12", "D13", "D14"):
            continue
        m, i, tgt = model(case, HALF_H), case["refused"]["object"], case["refused"]["target"]
        dep = m.option(i, m.st, tgt)
        with BN.Openings(m, SIDES) as A:
            cid = m.option(i, m.st, tgt)
            log = [x for x in A.log if x["object"] == i][-1:] if cid and not dep else []
        rest = None
        if cid:
            st2 = [(*tgt, 1) if j == i else s for j, s in enumerate(m.st)]
            todo = [j for j, g in case["goals"].items() if j != i and (math.hypot(st2[j][0] - g[0], st2[j][1] - g[1]) > 0.02)]
            with BN.Openings(m, SIDES):
                rest = {m.objs[j]: m.option(j, st2, case["goals"][j]) for j in todo}
        out.append({"case": lab, "object": m.objs[i], "deployed": dep, "with_contract_A": cid, "opening": log and log[0], "other_unmet_goals_then": rest, "moves_left": case["moves_left"]})
    return out


if __name__ == "__main__":
    res = main()
    (HERE / "p1_cases.json").write_text(json.dumps(res, indent=1) + "\n")
    for x in res:
        print(json.dumps(x))
