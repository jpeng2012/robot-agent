"""ATT4-P2A: what the three planners decide on P1b's sealed decision snapshots (CPU, no simulator, no motion).

  1. plans      deployed shape / contract H (fully open) / contract A (partial), on the ESTIMATED scene, for the seven clearance refusals.
                Joint margins missing from the capture's cache are treated as passing and counted.
  2. D04, D08   the refused move under {deployed, height-aware} x {estimated, true positions} x {estimated, true sizes}. The true values come
                from ATT4-P1's records and are used here only: a diagnosis after the fact, never an input of an arm.

Writes p2_cases.json. `p2_cases.py run` repeats part 2 on the captures of an ATT4-P2A run."""
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p1"), str(HERE.parent / "hand_model")]
import p2_bench as B2  # noqa: E402
import hm_study as ST  # noqa: E402

BN, ROOT = B2.BN, B2.ROOT
SNAP = ROOT / "out/att3p1b_att2/round0"
SEVEN = ("D04", "D07", "D08", "D09", "D12", "D13", "D14")


def load(case, key):
    return build(json.loads((SNAP / f"{key.replace('@', '__')}.snapshot.json").read_text()))


def build(s):
    import p1b_apply as AP
    import v2_f048_worker as G
    import v2_f052_worker as F52
    m = AP.model_from_snapshot(s, G, F52)
    return s, m, G, tuple(tuple(o["pose"]) + (o["placed"],) for o in s["view"]["objects"])


def plan(m, G, st, left, ctx):
    t0, u0 = time.time(), m.sim.unverified
    with ctx as C:
        p = G.make_plan(m, "nominal", st, max_moves=left)
        used = getattr(C, "log", [])
        steps = [{"object": m.objs[s["object"]], "candidate": s["candidate"], "target": [round(v, 4) for v in s["target"][:3]]} for s in p["steps"] or []]
        under = [x for x in used if any(x["object"] == s["object"] and x["candidate"] == s["candidate"] for s in p["steps"] or [])]
    return {"action": p["action"], "steps": steps, "accepted_by_the_new_check": under[-3:], "nodes": p["nodes"], "seconds": round(time.time() - t0, 2), "margins_not_checked": (m.sim.unverified - u0) // 2}


class Nothing:
    log = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def plans():
    out, P = {}, B2.panel()
    for c in SEVEN:
        s, m, G, st = load(c, P[c]["key"])
        left = s["view"]["moves_left"]
        out[c] = {"moves_left": left, "deployed": plan(m, G, st, left, Nothing()), "H_full_opening": plan(m, G, st, left, B2.HeightAware(m)), "A_partial_opening": plan(m, G, st, left, BN.Openings(m, tuple(B2.SIDES)))}
    return out


def recorded_truth(job):
    import p1_handpaths as HP
    import numpy as np
    D = HP.deployed_steps()
    for (tag, label), z, st in HP.runs():
        if tag == f"w{job:02d}" and label == "m|episode":
            k, (W, t) = D[tag][0] - 1, HP.frame(st)
            out = {}
            for j, n in enumerate(st["objects"]):
                p, R = W @ z["object_pos"][k, j] + t, W @ z["object_mat"][k, j].reshape(3, 3)
                out[n] = (float(p[0]), float(p[1]), float(np.arctan2(R[1, 0], R[0, 0])))
            return out


def decomposition(built, true):
    s, m, G, st = built
    ref, rest = s["view"]["refused"], list(m.rest_z)
    i, tgt = ref["object"], tuple(ref["target"])
    est_rad, est_obs, out = list(m.rad), list(m._f052.obstacles), []
    extra = next((n for n in true if n not in m.objs), None)

    def near(yaw, ref_):                                                # the same quarter turn as the estimate
        q = math.pi / 2
        return yaw + q * round((ref_ - yaw) / q)
    st_true = tuple((true[o][0], true[o][1], near(true[o][2], st[j][2]) if ST.kind(o) == "box" else st[j][2], st[j][3]) for j, o in enumerate(m.objs))
    for pos in ("estimated", "true"):
        for size in ("estimated", "true"):
            x = st if pos == "estimated" else st_true
            m.rad = est_rad if size == "estimated" else [ST.radius(o) for o in m.objs]
            m._f052.obstacles = [((true[extra][:2] if pos == "true" else o[:2]) + ((ST.radius(extra),) if size == "true" else (o[2],))) if extra else o for o in map(tuple, est_obs)]
            if pos == "true" and extra and not est_obs:                 # the observer missed it
                m._f052.obstacles = [true[extra][:2] + (ST.radius(extra),)]
            m.rest_z = rest if size == "estimated" else [0.8 + ST.HALF_H[o] for o in m.objs]
            u0 = m.sim.unverified
            dep = m.option(i, x, tgt)
            import v2_f060_worker as F60
            slack = max(min(c["grasp_m"], c["place_m"]) for c in F60.move_slack(m, i, x, tgt, joint=False)["candidates"])
            with B2.HeightAware(m) as HA:
                sol = HA.solids(i, x)
                best = max((HA.clear(i, x[i], tgt, c, sol)[0], c["id"]) for c in m.cands[i])
            out.append({"positions": pos, "sizes": size, "deployed_accepts": dep is not None, "deployed_slack_mm": round(1000 * slack, 1), "height_aware_accepts": best[0] >= B2.H["clear_m"], "height_aware_clearance_mm": round(1000 * best[0], 1), "candidate": best[1],
                        "margins_not_checked": (m.sim.unverified - u0) // 2})
    err = {o: round(1000 * math.hypot(st[j][0] - true[o][0], st[j][1] - true[o][1]), 1) for j, o in enumerate(m.objs)}
    return {"object": m.objs[i], "position_error_mm": err, "size_error_mm": {o: round(1000 * (r - ST.radius(o)), 1) for o, r in zip(m.objs, est_rad)}, "table": out}


def after_run():
    """`p2_cases.py run`: the same table on ATT4-P2A's own captures (its decision_*.json, written after the arms)."""
    out = {f.stem[9:]: decomposition(build(x["snapshot"]), {o: tuple(v) for o, v in x["truth"].items()}) for f in sorted(B2.OUT.glob("decision_*.json")) for x in [json.loads(f.read_text())]}
    (HERE / "p2_cases_run.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def main():
    out = {"schema": "att4.p2.cases.v1", "clear_m": B2.H["clear_m"], "plans": plans(), "refused_move": {c: decomposition(load(c, B2.panel()[c]["key"]), recorded_truth(j)) for c, j in (("D04", 8), ("D08", 9))}}
    (HERE / "p2_cases.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for c, x in out["plans"].items():
        print(c, "left", x["moves_left"], {k: (v["action"], [(s["object"], s["candidate"]) for s in v["steps"]], v["nodes"], v["seconds"], v["margins_not_checked"]) for k, v in x.items() if k != "moves_left"})
        print("    ", x["H_full_opening"]["accepted_by_the_new_check"])
    for c, x in out["refused_move"].items():
        print(c, {k: v for k, v in x.items() if k != "table"})
        for t in x["table"]:
            print("   ", t)


if __name__ == "__main__":
    print(json.dumps(after_run(), indent=1, default=float)) if sys.argv[1:] == ["run"] else main()
