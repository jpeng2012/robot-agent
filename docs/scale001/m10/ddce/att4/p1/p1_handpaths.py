"""ATT4-P1 hand paths: offline comparison of hand shapes on recorded trajectories (CPU, diagnostic only; protocol §6).
Reads out/att4_p1/paths and the result rows; changes no deployed check, and nothing at run time imports it.

  python p1_handpaths.py            writes p1_handpaths.json

Shapes: `deployed` 58 x 30 mm rectangle at the grasp and release poses, neighbours as circles; `real` the simulator's hand
hulls along the whole recorded path (mj_geomDistance); `height` the palm and each finger as a bounding box, same path.
Neighbours are boxes or cylinders with the simulator's sizes, at their true recorded poses."""
import collections
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "hand_model"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np  # noqa: E402
import hm  # noqa: E402
import hm_study as ST  # noqa: E402

ROOT = hm.ROOT
PATHS = ROOT / "out/att4_p1/paths"
OPEN_PHASES = ("approach", "descent", "release", "retreat")
CARRY = ("lift", "transport", "placement")
ROOM_M, SHIFT_M, N_VIRTUAL, SEED = 0.008, 0.005, 24, 20261222
CASES = {"D03": "similar_cycle_571111@nominal", "U10": "distinct_crowded_560204@clean", "D04": "distinct_crowded_570205@clean", "D08": "similar_crowded_561200@clean", "D13": "similar_crowded_571204@clean"}      # in job order, from job 6


# ------------------------------------------------------------------ reading
def runs(paths=PATHS):
    """{(worker, label): (columns, static model)}, files of one run joined in order."""
    out, models = {}, {}
    for idx in sorted(Path(paths).glob("*_index.jsonl")):
        for x in (json.loads(v) for v in idx.read_text().splitlines()):
            if "file" in x:
                out.setdefault((x["tag"], x["label"], x["model"]), []).append(x["file"])
    for (tag, label, mid), files in out.items():
        if mid not in models:
            models[mid] = json.loads((Path(paths) / f"model_{mid}.json").read_text())
        zs, base, cols = [dict(np.load(Path(paths) / f)) for f in files], 0, {}
        for z in zs:
            z["c_row"] = z["c_row"].astype(int) + base
            base += len(z["sim_time"])
        for k in zs[0]:
            parts = [z[k] for z in zs if not (k.startswith("c_") and len(z["c_row"]) == 0)]
            cols[k] = np.concatenate(parts) if parts else zs[0][k]
        yield (tag, label), cols, models[mid]


def deployed_steps():
    """{worker tag: (steps of the deployed episode incl. its set-up, steps the episode counted)}. What follows them under the same label is D2's
    determinism check: recorded actions replayed from the refusal state with no monitor, then undone. It is not a task motion."""
    out = {}
    for f in (PATHS.parent / "roundfinal").glob("w*_P1A.jsonl"):
        x = json.loads(f.read_text().splitlines()[-1])
        key = {v: k for k, v in CASES.items()}[x["key"]]
        out[f"w{6 + list(CASES).index(key):02d}"] = (x["steps"]["deployed"], x["episode"]["steps"])
    return out


def task_only(z, tag, label, D):
    """The columns without the unmonitored replay and without the episode's set-up motion."""
    if label != "m|episode":
        keep = z["phase"] != "reset"
    else:
        n, a = D[tag][0], z["action"]
        still = (np.abs(a[:n, :6]).max(1) == 0) & (a[:n, 6] < 0)
        first = next(k for k in range(4, n) if still[k - 4:k + 1].all())    # the five still steps that end every set-up
        keep = (np.arange(len(z["sim_time"])) < n) & (np.arange(len(z["sim_time"])) > first)
    new = np.cumsum(keep) - 1
    c = keep[z["c_row"].astype(int)] if len(z["c_row"]) else np.zeros(0, bool)
    out = {k: (v[keep] if not k.startswith("c_") else v[c] if len(z["c_row"]) else v) for k, v in z.items()}
    out["c_row"] = new[out["c_row"].astype(int)] if len(out["c_row"]) else out["c_row"]
    return out


def moves(z):
    """Index ranges of single pick-and-places: split where time jumps (a restore) or a new grasp follows a placement."""
    n, cut = len(z["sim_time"]), [0]
    for k in range(1, n):
        if not 0.02 < z["sim_time"][k] - z["sim_time"][k - 1] < 0.08 or (z["skill"][k] == "reach_to_grasp" and z["skill"][k - 1] == "place") or z["active"][k] != z["active"][k - 1]:
            cut.append(k)
    return [np.arange(a, b) for a, b in zip(cut, cut[1:] + [n]) if (z["skill"][a:b] == "place").any() or (z["action"][a:b, 6] > 0).any()]


def phases(z, idx):
    """Phase per step: the action's own note if it left one, else from the skill, the gripper command and the height."""
    out, i = [], int(z["active"][idx[0]])
    grip, obj = z["grip_pos"][idx], z["object_pos"][idx, i]
    skill, close = z["skill"][idx], z["action"][idx, 6] > 0
    first = int(np.argmax(close)) if close.any() else len(idx) - 1
    z_grasp, rest = grip[first, 2], obj[first, 2]
    opened = z_open = None
    for k in range(len(idx)):
        note = str(z["phase"][idx[k]])
        if note:
            out.append(note)
        elif skill[k] != "place":
            out.append("closure" if close[k] else "approach" if grip[k, 2] - z_grasp > 0.03 else "descent")
        elif close[k] and opened is None:
            near = np.hypot(*(obj[k, :2] - obj[-1, :2])) < 0.01
            out.append("placement" if near else "transport" if obj[k, 2] - rest > 0.02 or "transport" in out else "lift")
        else:
            opened, z_open = (k, grip[k, 2]) if opened is None else (opened, z_open)
            out.append("retreat" if grip[k, 2] - z_open > 0.005 else "release")
    return np.array(out)


# ------------------------------------------------------------------ geometry
class Paths(hm.Hand):
    """hm.Hand at recorded poses, plus the height-aware boxes (slots 9 to 11 of its spare boxes)."""

    def __init__(self):
        super().__init__()
        self.boxes = []
        for ids in ([self.hand_ids[0]], [self.hand_ids[1], self.hand_ids[3]], [self.hand_ids[2], self.hand_ids[4]]):      # palm, finger 1, finger 2
            pts = np.concatenate([self._points(g, self.hand_ids[self.hand_ids.index(ids[0])]) for g in ids])
            lo, hi = pts.min(0), pts.max(0)
            self.boxes.append((self.hand_ids.index(ids[0]), (lo + hi) / 2, (hi - lo) / 2))

    def _points(self, g, ref):
        """Vertices of geom g in the frame of geom `ref` (same body), fingers wherever `local` puts them."""
        L = {i: (p, R) for i, p, R in self.local(hm.FULL)}
        m = self.m
        if m.geom_type[g] == self.mj.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        else:
            s = m.geom_size[g]
            v = np.array([[a, b, c] for a in (-s[0], s[0]) for b in (-s[1], s[1]) for c in (-s[2], s[2])])
        w = (L[g][1] @ v.T).T + L[g][0]
        return (w - L[ref][0]) @ L[ref][1]

    def put(self, pos, mat, shift=None):
        """Hand geoms at recorded world poses (order of p1_record.HAND_GEOMS = hand_ids). shift: extra opening per finger along the closing axis."""
        for a, i in enumerate(self.hand_ids):
            p = pos[a].copy()
            if shift is not None and a:
                p += shift[(a - 1) % 2]
            self._put(i, p, mat[a])
        for s, (a, c, h) in enumerate(self.boxes):
            i, src = self.box[9 + s], self.hand_ids[a]
            R = self.d.geom_xmat[src].reshape(3, 3).copy()
            self.m.geom_size[i], self.m.geom_rbound[i] = h, float(np.linalg.norm(h))
            self._put(i, self.d.geom_xpos[src] + R @ c, R)

    def solid(self, k, name, half, pos, R):
        return self._solid(k, (ST.kind(name), float(max(half[:2])), float(half[2])), pos, R)


def frame(st):
    f = st["world_to_skill"]
    return np.array(f["R"]), np.array(f["t"])


def closing(pos):
    u = (pos[1] - pos[2])[:2]
    return u / np.linalg.norm(u)


def measure(H, z, idx, ph, st, nbs, full=False, shift=None):
    """Lowest clearance per phase for `real` and `height`, and for the held object, over the path; `deployed` slack at the two poses.
    nbs: [(name, half, pos, R)] fixed neighbours (world). full: fingers moved out to 40 mm in the open phases."""
    i, name = int(z["active"][idx[0]]), st["objects"][int(z["active"][idx[0]])]
    half = st["half_size_m"][name]
    low = {m: collections.defaultdict(lambda: hm.MAXD) for m in ("real", "height", "object")}
    N = [H.solid(k + 1, n, h, p if shift is None else p + np.array([*shift[k], 0.0]), R) for k, (n, h, p, R) in enumerate(nbs)]
    for k, p in zip(idx, ph):
        if p in ("reset", "retreat (contract R)"):
            continue
        pos, mat = z["hand_geom_pos"][k], z["hand_geom_mat"][k].reshape(-1, 3, 3)
        s = None
        if full and p in OPEN_PHASES:                                    # along the fingers' own slide, also when the hand is tilted
            u, f = pos[1] - pos[2], np.abs(z["qpos_finger"][k])
            u = u / np.linalg.norm(u)
            s = (u * max(0.0, hm.FULL - f[0]), -u * max(0.0, hm.FULL - f[1]))
        H.put(pos, mat, s)
        carried = p in CARRY
        g = H.solid(0, name, half, z["object_pos"][k, i], z["object_mat"][k, i].reshape(3, 3)) if carried else None
        for j in N:
            low["real"][p] = min(low["real"][p], *(H._dist(h, j) for h in H.hand_ids))
            low["height"][p] = min(low["height"][p], *(H._dist(H.box[9 + s2], j) for s2 in range(3)))
            if carried:
                low["object"][p] = min(low["object"][p], H._dist(g, j))
    out = {m: {p: round(1000 * v, 2) for p, v in d.items()} for m, d in low.items()}
    out["deployed"] = round(1000 * deployed(z, idx, ph, st, nbs, shift), 2)
    return out


def deployed(z, idx, ph, st, nbs, shift=None):
    i, name = int(z["active"][idx[0]]), st["objects"][int(z["active"][idx[0]])]
    c = [(p[0] + (0 if shift is None else shift[k][0]), p[1] + (0 if shift is None else shift[k][1]), ST.radius(n, max(h[:2]))) for k, (n, h, p, _) in enumerate(nbs)]
    own, w, poses = ST.radius(name, max(st["half_size_m"][name][:2])), [], []
    for p, e in (("closure", 0), ("release", 0)):
        k = np.nonzero(ph == p)[0]
        if len(k):
            poses.append(idx[k[e]])
    for k in poses:
        w.append(ST.rect(own, z["object_pos"][k, i][:2], closing(z["hand_geom_pos"][k]), c))
    return min(w) if w else float("nan")


def judge(x):
    """Acceptance by each shape, and the reference: the real hand along the open phases (the deployed check covers no other)."""
    openp = lambda d: min([v for p, v in d.items() if p in OPEN_PHASES or p == "closure"], default=None)          # noqa: E731
    real, height = openp(x["real"]), openp(x["height"])
    who = min(((v, p) for p, v in x["real"].items() if p in OPEN_PHASES or p == "closure"), default=(None, None))[1]
    return None if real is None or x["deployed"] != x["deployed"] else {"real_mm": real, "phase": who, "deployed_ok": x["deployed"] >= 0, "height_ok": height >= 0, "overlap": real < 0, "room": real >= 1000 * ROOM_M}


def rates(js):
    out = {"n": len(js), "overlap": sum(j["overlap"] for j in js), "room": sum(j["room"] for j in js)}
    for m in ("deployed", "height"):
        acc, ref = [j for j in js if j[f"{m}_ok"]], [j for j in js if not j[f"{m}_ok"]]
        out[m] = {"accepted": len(acc), "false_acceptance": sum(j["overlap"] for j in acc), "refused": len(ref), "false_rejection": sum(j["room"] for j in ref),
                  "false_acceptance_phases": dict(collections.Counter(j["phase"] for j in acc if j["overlap"])), "worst_accepted_mm": min((j["real_mm"] for j in acc), default=None)}
    return out


def virtual(rng, z, idx, ph, st):
    """One neighbour at random beside the grasp or the release place: at least 5 mm of free gap to the object at both, centre within 14 cm."""
    i = int(z["active"][idx[0]])
    src, end = z["object_pos"][idx[0], i], z["object_pos"][idx[-1], i]
    names, own = [n for n in ST.HALF if not n.endswith("_b")], ST.radius(st["objects"][i])
    while True:
        n, c = names[rng.integers(len(names))], (src, end)[rng.integers(2)]
        r, a, yaw = rng.uniform(0.03, 0.14), rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi)
        h = [ST.HALF[n], ST.HALF[n], ST.HALF_H[n]]
        p = np.array([c[0] + r * math.cos(a), c[1] + r * math.sin(a), src[2] - st["half_size_m"][st["objects"][i]][2] + h[2]])
        if all(np.hypot(*(p[:2] - q[:2])) > own + ST.radius(n) + 0.005 for q in (src, end)):
            return n, h, p, hm.K.rz(yaw)


# ------------------------------------------------------------------ main
def contacts(z, idx, st):
    """Contacts of the robot with an object that is not being handled, and of the handled object with another, from the recorded list."""
    own = {g["id"]: g["owner"] for g in st["geoms"] if g["owner"] != "hand"}
    name, hits = st["objects"][int(z["active"][idx[0]])], collections.Counter()
    inside = np.isin(z["c_row"].astype(int), idx)
    for (a, b), f in zip(z["c_geom"][inside] if inside.any() else [], z["c_force"][inside] if inside.any() else []):
        oa, ob = own.get(int(a)), own.get(int(b))
        rob = any(st["geom_names"][int(g)].startswith(("robot0", "gripper0", "mobilebase0")) for g in (a, b))
        other = [o for o in (oa, ob) if o and o != name]
        if other and (rob or (oa and ob)):
            hits[other[0]] += 1
    return dict(hits)


def main():
    H, rng, rows, V = Paths(), np.random.default_rng(SEED), [], collections.defaultdict(list)
    seen, SW, D = set(), collections.defaultdict(list), deployed_steps()
    for (tag, label), z, st in runs():
        z = task_only(z, tag, label, D)
        for q, idx in enumerate(moves(z)):
            ph, i = phases(z, idx), int(z["active"][idx[0]])
            others = [(n, st["half_size_m"][n], z["object_pos"][idx[0], j], z["object_mat"][idx[0], j].reshape(3, 3)) for j, n in enumerate(st["objects"]) if j != i]
            w = float(np.nanmin(z["w_limit_m"][idx])) if np.isfinite(z["w_limit_m"][idx]).any() else hm.FULL
            r = {"worker": tag, "label": label, "move": q, "object": st["objects"][i], "steps": len(idx), "w_m": w, "contacts_other": contacts(z, idx, st), "stops": sorted({str(s) for s in z["stop"][idx]} - {""}),
                 "phases": dict(collections.Counter(ph.tolist())), "min_joint_margin_rad": float(np.minimum(z["qpos_arm"][idx] - np.array(st["joint_range"])[:, 0], np.array(st["joint_range"])[:, 1] - z["qpos_arm"][idx]).min())}
            if others:
                r["neighbours"] = [o[0] for o in others]
                r["actual"], r["full"] = measure(H, z, idx, ph, st, others), measure(H, z, idx, ph, st, others, full=True)
                key = (label.split("|")[0], r["object"], round(float(z["object_pos"][idx[-1], i, 0]), 3), r["actual"]["deployed"])
                if key not in seen:                                     # repeats of one move are one piece of geometry evidence
                    seen.add(key)
                    for a in ("actual", "full"):
                        V[f"recorded/{a}"].append(judge(r[a]))
                    for _ in range(10):
                        s = [SHIFT_M * math.sqrt(rng.uniform()) * np.array([math.cos(t), math.sin(t)]) for t in rng.uniform(-math.pi, math.pi, len(others))]
                        V["recorded/shifted"].append(judge(measure(H, z, idx, ph, st, others, shift=s)))
            elif (ph == "release").any() and label.split("|")[0] in ("a1", "a2"):
                for _ in range(N_VIRTUAL):
                    nb = [virtual(rng, z, idx, ph, st)]
                    a = "partial" if w < hm.FULL else "full"
                    x = measure(H, z, idx, ph, st, nb)
                    V[f"virtual/{a} opening as run"].append(judge(x))
                    c = [min((v for p, v in x[m].items() if p in CARRY), default=None) for m in ("real", "object")]
                    if None not in c:
                        SW[a].append(c)
                    if a == "partial":
                        V["virtual/partial opening, fingers moved out to full"].append(judge(measure(H, z, idx, ph, st, nb, full=True)))
                    e = SHIFT_M * math.sqrt(rng.uniform())
                    t = rng.uniform(-math.pi, math.pi)
                    y, true = judge(measure(H, z, idx, ph, st, nb, shift=[np.array([e * math.cos(t), e * math.sin(t)])])), judge(x)
                    if y and true:                                      # the shapes judge the shifted neighbour; the truth stays where it was
                        V[f"virtual/{a}, neighbour estimate off by up to 5 mm"].append({**y, "overlap": true["overlap"], "room": true["room"], "real_mm": true["real_mm"]})
            rows.append(r)
    out = {"runs": rows, "rates": {k: rates([j for j in v if j]) for k, v in sorted(V.items())},
           "carrying_virtual": {k: {"n": len(v), "hand_overlap": sum(a < 0 for a, _ in v), "object_overlap": sum(b < 0 for _, b in v)} for k, v in SW.items()}}
    (HERE / "p1_handpaths.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1, default=float))


if __name__ == "__main__":
    main()
