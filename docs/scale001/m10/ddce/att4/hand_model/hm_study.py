"""ATT4 hand-model safety study: four bounded checks on archived records and random scenes (CPU, designer-only).

  python hm_study.py            all parts; writes hm_study.json

  1 references   single refused moves that a scripted arm EXECUTED in simulation (ATT2-P2), true poses: does each model
                 predict the observed clean / not clean outcome?
  2 dispatched   first moves the deployed check ACCEPTED in the P1b final round and that were executed, estimated poses
  3 random       one neighbour at random distances and angles, exact poses: where does the 58 x 30 mm rectangle accept a
                 pose the real geometry does not (false acceptance), and refuse one with room (false rejection)?
  4 cases        the seven clearance refusals of P1b: best candidate per model and opening"""
import glob
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import hm  # noqa: E402
from hm import Q, ROOT  # noqa: E402

sys.path[:0] = [str(HERE.parent / "p0_analysis")]
import aperture_sweep as SW  # noqa: E402  (ATT4-P0: the seven cases, unchanged loaders)

HALF = {"cookie_dough": .0242, "ice_cube_m": .0169, "ice_cube_l": .0246, "ice_cube_s": .0151, "sugar_cube": .0141}     # simulator half widths
HALF_H = {"cookie_dough": .0239, "ice_cube_m": .0174, "ice_cube_l": .0193, "ice_cube_s": .0144, "sugar_cube": .0141}   # rest height of the body
for _t in (HALF, HALF_H):                                                # a look-alike copy of an object is named `<object>_b`
    _t.update({k + "_b": v for k, v in list(_t.items())})
ROUND = {"cookie_dough", "cookie_dough_b"}
WS = (.040, .036, .032, .028, .024)
DELTAS = (.0, .005, .008)
FINGER, HANDW, GAP = .058, .030, .010                                   # the deployed rectangle and body gap (read only)


def kind(n):
    return "cylinder" if n in ROUND else "box"


def solid(n, p, half=None):
    return (n, kind(n), HALF[n] if half is None else half, HALF_H[n], p[0], p[1], p[2])


def rect(own_r, centre, u, nb, reach=FINGER):
    """The deployed clearance (v2_f060_worker.clear_slack) for circles nb = [(x, y, r)]."""
    v, best = np.array([-u[1], u[0]]), 9.
    for x, y, r in nb:
        d = np.array([x, y]) - np.asarray(centre[:2])
        best = min(best, float(np.hypot(*d)) - (own_r + r + GAP), max(abs(float(d @ u)) - (reach + r), abs(float(d @ v)) - (HANDW + r)))
    return best


def radius(n, half=None):
    h = HALF[n] if half is None else half
    return h if n in ROUND else h * math.sqrt(2)


def close_dir(R):
    ca = Q.CLOSING_ANGLE
    u = (R @ Q.R_DOWN.T @ np.array([math.cos(ca), math.sin(ca), 0]))[:2]
    return u / np.hypot(*u)


def both(H, name, src, tgt, cid, others, w=hm.FULL, half=None, phases=None):
    """(deployed slack, per-phase real clearance) of one move. others: [(name, (x, y, yaw), half or None)]."""
    c, h = Q.cand_from_id(cid), HALF_H[name]
    hand = Q.hand_pose(src[:2], src[2], h, c)
    u, u2 = close_dir(hand[1]), close_dir(Q.release_pose(hand, src, tgt, h)[1])
    circ = [(p[0], p[1], radius(n, hf)) for n, p, hf in others]
    r = radius(name, half)
    m0 = min(rect(r, src, u, circ), rect(r, tgt, u2, circ))
    own = (kind(name), HALF[name] if half is None else half, h)
    kw = {} if phases is None else {"phases": phases}
    m1 = H.move(own, src, tgt, c, w, [solid(n, p, hf) for n, p, hf in others], held=min(own[1], w), **kw)
    return m0, m1


def references(H):
    out = []
    for f in sorted(glob.glob(str(ROOT / "docs/scale001/m10/ddce/att2/p2/**/*_T.jsonl"), recursive=True)):
        for line in open(f):
            r = json.loads(line)
            for t in r.get("traces") or []:
                p = t.get("privileged") or {}
                ref, at, e = p.get("reference") or {}, p.get("truth_at_S") or {}, (t.get("runtime") or {}).get("e0") or {}
                names = [n for n in at]
                if not ref.get("selection") or not e:
                    continue
                name = (ref.get("relevant_objects") or [None])[0]
                if name is None:
                    continue
                pose = {n: (v[0], v[1], v[3]) for n, v in at.items()}
                for s in ref["selection"]:
                    if s.get("candidate") is None or s.get("clean") is None:
                        continue
                    others = [(n, pose[n], None) for n in names if n != name]
                    m0, m1 = both(H, name, pose[name], e["target"], s["candidate"], others)
                    out.append({"key": r["key"], "src": Path(f).parent.parent.name, "object": name, "candidate": s["candidate"], "clean": bool(s["clean"]), "stratum": ref.get("stratum"),
                                "rect_m": m0, "real_m": {k: v[0] for k, v in m1.items()}, "real_by": {k: v[1:] for k, v in m1.items()}, "error": s.get("error")})
    seen, uniq = set(), []
    for x in out:
        k = (x["key"].split("@")[0], x["object"], x["candidate"], x["clean"], round(x["rect_m"], 4))
        if k not in seen:
            seen.add(k)
            uniq.append(x)
    return uniq


SKIPPED = []                                                           # executed runs whose first move has no archived target


def dispatched(H):
    import p1_posture
    T = {k: v["objects"] for k, v in p1_posture.tasks().items()}
    out, seen = [], set()
    for f in sorted(glob.glob(SW.S + "roundfinal/w*_P1A.jsonl")):
        for line in open(f):
            r = json.loads(line)
            b = (r.get("branches") or {}).get("refusal")
            if not b:
                continue
            e, names = b["runtime"]["e0"], T[r["key"].split("@")[0]]
            for arm, reps in b["runs"].items():
                for rep, x in reps.items():
                    if not isinstance(x, dict) or not x.get("moves") or x.get("alias_of"):
                        continue
                    mv = x["moves"][0]
                    d = (x.get("dispatch_trace") or [None])[0]
                    if d is None:                                       # library arms keep no trace: the plan's first step, if it is the move made
                        s0 = (((x.get("decision") or {}).get("plan") or {}).get("steps") or [None])[0]
                        if not s0 or (s0["object"], s0["candidate"]) != (mv["object"], mv["candidate"]):
                            SKIPPED.append((r["key"], arm, rep))
                            continue
                        d = s0
                    i = d["object"]
                    k = (r["key"], i, tuple(round(v, 6) for v in d["target"]), d["candidate"])
                    if mv is None:
                        continue
                    hit = {"stop": mv.get("stop"), "moved_mm": round(1000 * x["safety"]["disturbed_max_m"], 2) if len(x["moves"]) == 1 else None}
                    if k in seen:
                        next(o for o in out if o["k"] == [k[0], k[1], list(k[2]), k[3]])["obs"].append(hit)
                        continue
                    seen.add(k)
                    half = [rr if n in ROUND else rr / math.sqrt(2) for rr, n in zip(e["rad"], names)]
                    others = [(names[j], e["st"][j][:3], half[j]) for j in range(len(names)) if j != i] + [("cookie_dough", (ox, oy, 0.), rr) for ox, oy, rr in e.get("obstacles") or []]
                    m0, m1 = both(H, names[i], e["st"][i][:3], d["target"], d["candidate"], others, half=half[i])
                    out.append({"k": [k[0], k[1], list(k[2]), k[3]], "rect_m": m0, "real_m": {a: v[0] for a, v in m1.items()}, "obs": [hit]})
    return out


def random_scenes(a):
    """One neighbour around a grasp (approach only): the deployed slack against the real clearance."""
    seed, n = a
    H, r, out = hm.Hand(), np.random.default_rng([4, 2026, seed]), []
    names = list(HALF)[:5]
    for _ in range(n):
        o, nb = names[r.integers(5)], names[r.integers(5)]
        yaw, th, dist, nyaw = r.uniform(-np.pi, np.pi), r.uniform(-np.pi, np.pi), r.uniform(.03, .11), r.uniform(-np.pi, np.pi)
        src, p = (0.03, 0., yaw), (0.03 + dist * math.cos(th), dist * math.sin(th), nyaw)
        cid = "a000_f0_o+00_h+06_t+00" if kind(o) == "cylinder" or r.random() < .5 else "a090_f0_o+00_h+06_t+00"
        m0, m1 = both(H, o, src, (0.03, 0.2, yaw), cid, [(nb, p, None)], phases=("approach",))
        out.append((m0, *m1["approach"][:1], m1["approach"][2] or "", H.move((kind(o), HALF[o], HALF_H[o]), src, (0.03, .2, yaw), Q.cand_from_id(cid), hm.FULL, [solid(nb, p)], phases=("lift",))["lift"][0]))
    return out


def cases(a):
    lab, key, case, w = a
    H = hm.Hand()
    n = [x if x != "extra" else "cookie_dough" for x in case["names"]]
    i, tgt, st = case["refused"]["object"], case["refused"]["target"], case["st"]
    half = [r if c else r / math.sqrt(2) for r, c in zip(case["rad"], case["cylinder"])]
    others = [(n[j], st[j][:3], half[j]) for j in range(len(st)) if j != i] + [("cookie_dough", (x, y, 0.), r) for x, y, r in case["obstacles"]]
    best = None
    for ax in (range(0, 180, 15) if case["cylinder"][i] else (0, 90)):
        cid = f"a{ax:03d}_f0_o+00_h+06_t+00"
        if w < half[i] + .004:
            continue
        m0, m1 = both(H, n[i], st[i][:3], tgt, cid, others, w=w, half=half[i])
        c, h = Q.cand_from_id(cid), HALF_H[n[i]]
        hand = Q.hand_pose(st[i][:2], st[i][2], h, c)
        circ = [(p[0], p[1], radius(nm, hf)) for nm, p, hf in others]
        r = radius(n[i], half[i])
        rw = min(rect(r, st[i], close_dir(hand[1]), circ, .018 + w), rect(r, tgt, close_dir(Q.release_pose(hand, st[i], tgt, h)[1]), circ, .018 + w))
        body = min(min(math.hypot(p[0] - q[0], p[1] - q[1]) - r - radius(nm, hf) - GAP for nm, p, hf in others) for q in (st[i], tgt))
        x = {"axis": ax, "rect_mm": 1000 * m0, "rect_at_w_mm": 1000 * rw, "body_mm": 1000 * body, "open_hand_mm": 1000 * min(m1["approach"][0], m1["retreat"][0]),
             "carry_mm": 1000 * min(m1[k][0] for k in ("lift", "transport", "lower")), "by": {k: [v[1], v[2]] for k, v in m1.items()}, "phases_mm": {k: round(1000 * v[0], 1) for k, v in m1.items()}}
        if best is None or min(x["open_hand_mm"], x["body_mm"]) > min(best["open_hand_mm"], best["body_mm"]):
            best = x
    return lab, key, n[i], round(1000 * half[i], 1), w, best


def main():
    H, out = hm.Hand(), {}
    out["outline_mm"] = [{"geom": H.m.geom(i).name, "min": (1000 * p.min(0)).round(1).tolist(), "max": (1000 * p.max(0)).round(1).tolist()} for i, p in hm.outline(H)]
    out["references"], out["dispatched"] = references(H), dispatched(H)
    out["dispatched_without_a_target"] = len(SKIPPED)
    with Pool(16) as p:
        R = [x for y in p.map(random_scenes, [(s, 2500) for s in range(16)]) for x in y]
        cs = [(*c, w) for c in SW.load() if c[0] in ("D04", "D07", "D08", "D09", "D12", "D13", "D14") for w in WS]
        out["cases"] = p.map(cases, cs, chunksize=1)
    m0, m1 = np.array([x[0] for x in R]), np.array([x[1] for x in R])
    acc = m0 >= 0
    out["random"] = {"n": len(R), "rect_accepts": int(acc.sum()), "rect_refuses": int((~acc).sum()),
                     "accepted_but_real_overlap": int((acc & (m1 < 0)).sum()), "accepted_with_less_than_mm": {str(int(1000 * d)): int((acc & (m1 < d)).sum()) for d in DELTAS if d},
                     "worst_real_when_accepted_mm": float(1000 * m1[acc].min()), "by_part_when_accepted_under_5mm": {k: int(sum(1 for a, b, c in zip(acc, m1, R) if a and b < .005 and c[2] == k)) for k in ("palm", "finger")},
                     "refused_with_real_at_least_mm": {str(int(1000 * d)): int((~acc & (m1 >= d)).sum()) for d in DELTAS}}
    (HERE / "hm_study.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


if __name__ == "__main__":
    o = main()
    for x in o["outline_mm"]:
        print(x)
    print("REFERENCES", len(o["references"]))
    for x in o["references"]:
        print(x["key"], x["object"], x["candidate"], "CLEAN" if x["clean"] else "NOT CLEAN", x["stratum"], "rect %.1f" % (1000 * x["rect_m"]), {k: round(1000 * v, 1) for k, v in x["real_m"].items()})
    D = o["dispatched"]
    lo = sorted(D, key=lambda x: min(x["real_m"]["approach"], x["real_m"]["retreat"]))
    print("DISPATCHED skipped", o["dispatched_without_a_target"], "unique", len(D), "runs", sum(len(x["obs"]) for x in D), "real open-hand <0:", sum(min(x["real_m"]["approach"], x["real_m"]["retreat"]) < 0 for x in D), "<5mm:", sum(min(x["real_m"]["approach"], x["real_m"]["retreat"]) < .005 for x in D),
          "carry<0:", sum(min(x["real_m"][k] for k in ("lift", "transport", "lower")) < 0 for x in D), "stops:", [z["stop"] for x in D for z in x["obs"] if z["stop"]])
    for x in lo[:8]:
        print("  ", x["k"][0], x["k"][3], "rect %.1f" % (1000 * x["rect_m"]), {k: round(1000 * v, 1) for k, v in x["real_m"].items()}, x["obs"][:3])
    print("RANDOM", o["random"])
    for c in o["cases"]:
        b = c[5]
        print(*c[:5], b and ("ax", b["axis"], "rect %.1f rect@w %.1f body %.1f OPEN %.1f carry %.1f" % tuple(b[k] for k in ("rect_mm", "rect_at_w_mm", "body_mm", "open_hand_mm", "carry_mm")), b["by"]["approach"], b["by"]["transport"]))
