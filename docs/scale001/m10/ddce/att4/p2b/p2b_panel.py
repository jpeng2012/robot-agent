"""ATT4-P2B: registration of the one scene draw, and an INDEPENDENT check of what it kept (CPU). Uses no code of the selector for the proof.

  python p2b_panel.py register     before the draw: hashes of every file the selection reads, seeds, quotas, thresholds, order -> p2b_draw_registration.json
  python p2b_panel.py check FILE   after it: accounting of every seed taken, and a second proof for each kept holder -> <FILE>_check.json

SECOND PROOF. The statement of p2b_exclude.prove (no pose of the declared family is free of overlap, at 40 and at 39 mm), proved another way: own pose formula, own
motion bound (exact radii at the box centre), depth-first instead of best-first, and instead of MuJoCo's distance the exact penetration depth of two convex
polytopes (separating axes: all face normals and all edge pairs). 0.01 mm is held back for rounding. Shared with the selector: the hand's mesh file, the scene, and
the definition of the family. Like the first proof it shows overlap, not 2 mm of it."""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
RESERVE_M, TABLE_Z = 1e-5, 0.8
HALF, HALF_H = 0.0080, 0.0144                                           # the cube
WALL0, R0, HOLDER_H = 0.0125, 0.055, 0.034                              # the holder
REST = -math.asin(0.12690608620760666)                                  # the arm's rest orientation leans the hand 7.3 degrees about its closing axis (v2_f045_worker.TRAIN_R_DOWN); the family's tilt counts from there
PAD = 2e-4                                                              # more than the closing axis' slope in that orientation (6e-5 rad)
LO = np.array([0.0, -0.011, 0.0, REST - math.radians(30) - PAD, -0.004, -0.05 - PAD])     # offsets along and across the closing axis, yaw, tilt, height, roll
HI = np.array([0.0, 0.011, 0.0, REST + math.radians(30) + PAD, 0.018, 0.05 + PAD])


def hand(w):
    """[(vertices, face normals, edge directions)] of the five colliding parts in the closing frame: x the closing axis, z up, origin at the grip point."""
    import mujoco
    from robosuite.utils.mjcf_utils import xml_path_completion
    from scipy.spatial import ConvexHull
    m = mujoco.MjModel.from_xml_path(xml_path_completion("grippers/panda_gripper.xml"))
    d = mujoco.MjData(m)
    d.qpos[m.joint("finger_joint1").qposadr[0]], d.qpos[m.joint("finger_joint2").qposadr[0]] = w, -w
    mujoco.mj_forward(m, d)
    s = m.site("grip_site").id
    names = ("hand_collision", "finger1_collision", "finger2_collision", "finger1_pad_collision", "finger2_pad_collision")
    P = {}
    for n in names:
        i = m.geom(n).id
        if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[i]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
        else:
            v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * m.geom_size[i]
        P[n] = (v @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i] - d.site_xpos[s]) @ d.site_xmat[s].reshape(3, 3)
    c = P["finger2_pad_collision"].mean(0) - P["finger1_pad_collision"].mean(0)     # the closing axis, measured, not taken from the selector
    c, z = c / np.linalg.norm(c), np.array([0.0, 0.0, -1.0])            # the site's z points out of the hand, which points down
    A, out = np.stack([c, np.cross(z, c), z]), []
    assert abs(c[2]) < 1e-6
    for n in names:
        v = P[n] @ A.T
        h = ConvexHull(v)
        E = {}
        for f in h.simplices:
            for a, b in ((0, 1), (1, 2), (0, 2)):
                e = v[f[a]] - v[f[b]]
                e /= np.linalg.norm(e)
                e = e if e[np.argmax(np.abs(e))] > 0 else -e
                E[tuple(np.round(e, 9))] = e
        N = {tuple(np.round(q, 9)): q for q in h.equations[:, :3]}
        out.append((v[h.vertices].copy(), np.array(list(N.values())), np.array(list(E.values()))))
    return out


@njit(cache=False)
def _depth(V, N, E, hx, hy, hz, need):
    """Penetration depth of the polytope (vertices V, normals N, edges E, all in the wall's frame) and the wall's box: the least over all separating-axis candidates.
    Stops as soon as it is below `need`."""
    low = 1e9
    h = (hx, hy, hz)
    for q in range(3 + N.shape[0] + 3 * E.shape[0]):
        if q < 3:
            n0, n1, n2 = (1.0, 0.0, 0.0) if q == 0 else (0.0, 1.0, 0.0) if q == 1 else (0.0, 0.0, 1.0)
        elif q < 3 + N.shape[0]:
            n0, n1, n2 = N[q - 3, 0], N[q - 3, 1], N[q - 3, 2]
        else:
            k = q - 3 - N.shape[0]
            e = E[k // 3]
            n0, n1, n2 = (0.0, -e[2], e[1]) if k % 3 == 0 else (e[2], 0.0, -e[0]) if k % 3 == 1 else (-e[1], e[0], 0.0)
            r = math.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
            if r < 1e-9:
                continue
            n0, n1, n2 = n0 / r, n1 / r, n2 / r
        b = abs(n0) * h[0] + abs(n1) * h[1] + abs(n2) * h[2]
        lo, hi = 1e9, -1e9
        for i in range(V.shape[0]):
            x = V[i, 0] * n0 + V[i, 1] * n1 + V[i, 2] * n2
            lo, hi = min(lo, x), max(hi, x)
        low = min(low, hi + b, b - lo)
        if low < need:
            return low
    return low


@njit(cache=False)
def _turn(M, X, out):
    for i in range(X.shape[0]):
        for k in range(3):
            out[i, k] = X[i, 0] * M[k, 0] + X[i, 1] * M[k, 1] + X[i, 2] * M[k, 2]


@njit(cache=False)
def _prove(vs, ns, es, walls, lo0, hi0, w, half, cube_yaw, limit, reserve):
    """(proved, boxes, the open box). A point of the hand is Rz(yaw) [ (a, b, z) + Ry(roll) Rx(tilt) q ]. From the centre of a box of poses to any member it moves by at most
    |change of (a, b, z)| + 2 sin(dtilt/2) |q|_yz + 2 sin(droll/2) |Rx q|_xz + 2 sin(dyaw/2) |p|_xy, the last two taken at the centre."""
    weight = np.array([1.0, 1.0, 0.09, 0.05, 1.0, 0.08])
    stack, top, n = np.empty((4000, 2, 6)), 1, 0
    stack[0, 0], stack[0, 1] = lo0, hi0
    last = (0, 0)
    vb, nb, eb = np.empty((400, 3)), np.empty((800, 3)), np.empty((1200, 3))
    vw, nw, ew = np.empty((400, 3)), np.empty((800, 3)), np.empty((1200, 3))
    while top:
        top -= 1
        lo, hi = stack[top, 0].copy(), stack[top, 1].copy()
        n += 1
        c, d = (lo + hi) / 2, (hi - lo) / 2
        a_min = 0.0 if lo[0] <= 0.0 <= hi[0] else min(abs(lo[0]), abs(hi[0]))
        t = c[2] - cube_yaw
        if w - half * (abs(math.cos(t)) + abs(math.sin(t)) - d[2]) - a_min < 0.001:
            continue                                                    # nowhere in this box is the cube between the fingers
        shift = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[4] ** 2)
        ct, st, cr, sr = math.cos(c[3]), math.sin(c[3]), math.cos(c[5]), math.sin(c[5])
        T = np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]])
        M = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]]) @ T
        done = False
        for attempt in range(41):                                       # first the pair that settled the box before this one
            if attempt == 0:
                p, k = last
            else:
                p, k = (attempt - 1) % 5, (attempt - 1) // 5
                if (p, k) == last:
                    continue
            V, N, E = vs[p], ns[p], es[p]
            r_tilt = r_roll = r_yaw = 0.0
            for i in range(V.shape[0]):
                q0, q1, q2 = V[i, 0], V[i, 1], V[i, 2]
                r_tilt = max(r_tilt, q1 * q1 + q2 * q2)
                z = st * q1 + ct * q2
                r_roll = max(r_roll, q0 * q0 + z * z)
                x = M[0, 0] * q0 + M[0, 1] * q1 + M[0, 2] * q2 + c[0]
                y = M[1, 0] * q0 + M[1, 1] * q1 + M[1, 2] * q2 + c[1]
                vb[i, 0], vb[i, 1], vb[i, 2] = x, y, M[2, 0] * q0 + M[2, 1] * q1 + M[2, 2] * q2 + c[4]
                r_yaw = max(r_yaw, x * x + y * y)
            need = shift + 2 * math.sin(d[3] / 2) * math.sqrt(r_tilt) + 2 * math.sin(d[5] / 2) * math.sqrt(r_roll) + 2 * math.sin(min(d[2], math.pi) / 2) * math.sqrt(r_yaw) + reserve
            g = walls[k]                                                # x, y, z of its centre from the cube's, yaw, half sizes
            cw, sw = math.cos(c[2] - g[3]), math.sin(c[2] - g[3])
            Q = np.array([[cw, -sw, 0.0], [sw, cw, 0.0], [0.0, 0.0, 1.0]])
            ox, oy = math.cos(g[3]) * g[0] + math.sin(g[3]) * g[1], -math.sin(g[3]) * g[0] + math.cos(g[3]) * g[1]
            _turn(Q, vb[:V.shape[0]], vw)
            far = False                                                 # the wall's own three axes first, without the normals
            for axis in range(3):
                o, h = (ox, g[4]) if axis == 0 else (oy, g[5]) if axis == 1 else (g[2], g[6])
                lo_, hi_ = 1e9, -1e9
                for i in range(V.shape[0]):
                    vw[i, axis] -= o
                    lo_, hi_ = min(lo_, vw[i, axis]), max(hi_, vw[i, axis])
                if hi_ + h <= need or h - lo_ <= need:
                    far = True
                    break
            if far:
                continue
            QM = Q @ M
            _turn(QM, N, nw)
            _turn(QM, E, ew)
            if _depth(vw[:V.shape[0]], nw[:N.shape[0]], ew[:E.shape[0]], g[4], g[5], g[6], need) > need:
                last, done = (p, k), True
                break
        if done:
            continue
        j = int(np.argmax((hi - lo) * weight))
        if (hi - lo)[j] * weight[j] < 1e-6 or n > limit or top + 2 >= 4000:
            return False, n, np.stack((lo, hi))
        mid = (lo[j] + hi[j]) / 2
        stack[top], stack[top + 1] = np.stack((lo, hi)), np.stack((lo, hi))
        stack[top, 1, j], stack[top + 1, 0, j] = mid, mid
        top += 2
    return True, n, np.zeros((2, 6))


def holder_walls(s):
    (x, y, _), (hx, hy, a0), r = s["pose"]["slim_cube"], s["pose"]["holder"], s["pocket_m"]
    t, out = WALL0 * r / R0, []
    for k in range(8):
        a = a0 + k * math.pi / 4
        out.append([hx - x + (r + t) * math.cos(a), hy - y + (r + t) * math.sin(a), HOLDER_H / 2 - HALF_H, a, t, (r + 2 * t) * math.tan(math.pi / 8), HOLDER_H / 2])
    return np.array(out)


def _part(a):
    s, w, k, n, limit, reserve = a
    H = hand(w)
    lo, hi = LO.copy(), HI.copy()
    lo[0], hi[0], lo[2], hi[2] = -(w - HALF - 0.001), w - HALF - 0.001, 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
    ok, boxes, left = _prove([h[0] for h in H], [h[1] for h in H], [h[2] for h in H], holder_walls(s), lo, hi, w, HALF, s["pose"]["slim_cube"][2], limit, reserve)
    return bool(ok), int(boxes), left.tolist()


def second_proof(s, w, workers=20, parts=120, limit=200_000_000, reserve=RESERVE_M):
    """reserve: metres of motion held back everywhere. After the run it also covers how far the settled holder is from the upright model (p2b_verify)."""
    from multiprocessing import get_context
    with get_context("spawn").Pool(workers) as P:
        R = P.map(_part, [(s, w, k, parts, limit, reserve) for k in range(parts)], chunksize=1)
    return {"proved": all(r[0] for r in R), "parts": len(R), "boxes": sum(r[1] for r in R), "open": [r[2] for r in R if not r[0]][:2]}


# ------------------------------------------------------------------ registration
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def register(commit="fc1245a"):
    import importlib.metadata as md
    seen = set()
    sys.addaudithook(lambda e, a: seen.add(str(a[0])) if e == "open" and isinstance(a[0], (str, Path)) else None)
    sys.path.insert(0, str(HERE))
    import p2b_exclude as X
    import p2b_scenes as S
    for k, n in (("alone", 1), ("holder", 8), ("blocks", 8), ("roomy", 4)):         # DEVELOPMENT seeds, to see which files the rule reads
        for i in range(n):
            S.consider((k, S.DEV[k] + i))
    import mujoco  # noqa: F401
    files = {str(Path(getattr(m, "__file__", None) or "/").resolve()) for m in list(sys.modules.values())} | {str(Path(f).resolve()) for f in seen if Path(f).is_file()}
    own = sorted(str(Path(f).relative_to(ROOT)) for f in files if Path(f).is_relative_to(ROOT) and "__pycache__" not in f and not f.endswith(("p2b_panel.py", "p2b_draw_registration.json")) and "/.git/" not in f)
    changed = [f for f in own if subprocess.run(["git", "diff", "--quiet", commit, "--", f], cwd=ROOT).returncode or subprocess.run(["git", "cat-file", "-e", f"{commit}:{f}"], cwd=ROOT, capture_output=True).returncode]
    assert not changed, f"not as reviewed: {changed}"
    import robosuite
    A = Path(robosuite.__file__).parent / "models/assets"               # MuJoCo opens these itself: the hand's and the arm's shapes and joints, and the mobile base
    hand_files = sorted(str(f) for d in ("grippers/meshes/panda_gripper", "robots/panda", "bases") for f in (A / d).rglob("*") if f.is_file()) + [str(A / "grippers/panda_gripper.xml")]
    out = {"schema": "att4.p2b.draw_registration.v1", "reviewed_commit": subprocess.run(["git", "rev-parse", commit], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
           "command": "python docs/scale001/m10/ddce/att4/p2b/p2b_scenes.py select", "order_of_kinds": list(S.KINDS), "first_seeds": S.EVAL, "order_of_seeds": "upwards by one from the first; the first that pass are kept; stops when the quota is met",
           "quota": S.QUOTA, "most_seeds_per_kind": S.MAX_DRAWS, "replacement": "none", "thresholds": {"least_overlap_mm": S.OVERLAP_MM, "search_uncertainty_mm": X.UNCERTAIN_MM, "openings_proved_m": [X.NOMINAL_M, X.MEASURED_M], "planned_clearance_m": S.B2.H["clear_m"],
           "tilt_rad": X.TILT_RAD, "roll_rad": X.ROLL_RAD, "heights_m": X.HEIGHTS_M, "across_m": X.ACROSS_M, "least_side_room_m": X.LEAST_M, "looks": S.REPEATS}, "pocket_m": S.POCKET_M, "roomy_m": S.ROOMY_M, "face_m": S.FACE_M,
           "versions": {**{p: md.version(p) for p in ("mujoco", "numpy", "scipy", "robosuite")}, "python": sys.version.split()[0]}, "sha256": {f: sha(ROOT / f) for f in own}, "sha256_robosuite_assets": {str(Path(f).relative_to(A)): sha(f) for f in hand_files},
           "check_afterwards": {"p2b_panel.py": sha(__file__), "rule": "every kept holder must pass the second proof at both openings; if one does not, stop and report: no replacement"}}
    (HERE / "p2b_draw_registration.json").write_text(json.dumps(out, indent=1) + "\n")
    print(len(own), "files as reviewed;", len(hand_files), "robosuite asset files;", out["versions"])


def _again(a):
    import p2b_scenes as S
    what, s, rec = S.consider(a)
    d = S.draw(*a)
    return a, what, None if d is None else d["layout_tries"], rec, s


def check(f):
    from multiprocessing import Pool
    sys.path.insert(0, str(HERE))
    import p2b_scenes as S
    import robosuite
    A = Path(robosuite.__file__).parent / "models/assets"
    D = json.loads(Path(f).read_text())
    reg = json.loads((HERE / "p2b_draw_registration.json").read_text())
    out = {"schema": "att4.p2b.panel_check.v1", "panel_sha256": sha(f), "files_as_registered": all(sha(ROOT / k) == v for k, v in reg["sha256"].items()) and all(sha(A / k) == v for k, v in reg["sha256_robosuite_assets"].items()), "complete": S.complete(D, D["first_seeds"]), "seeds": {}, "holders": {}}
    todo = [(k, row[0]) for k in S.KINDS for row in D["log"][k]]
    with Pool(20) as P:                                                 # every seed taken, judged again, one by one
        again = {a: (what, tries, rec, s) for a, what, tries, rec, s in P.imap_unordered(_again, todo, chunksize=2)}
    same = True
    for k in S.KINDS:
        rows = []
        for seed, what, _ in D["log"][k]:
            w2, tries, rec, s = again[(k, seed)]
            same &= w2 == what or (w2 == "kept" and what.startswith("undecided: no overlap-free"))
            rows.append({"seed": seed, "what": what, "layout_tries": tries, "open_hand_mm": (rec.get("open_hand") or {}).get("nominal_mm"), "looks": rec.get("looks")})
        out["seeds"][k] = rows
    out["every_seed_judged_the_same_again"] = bool(same)
    for x in D["scenes"]:
        if x["kind"] == "holder":
            out["holders"][x["scene"]["seed"]] = r = {f"{1000 * w:.0f} mm": second_proof(x["scene"], w) for w in (0.040, 0.039)}
            print(x["scene"]["seed"], r, flush=True)
    out["ok"] = bool(out["files_as_registered"] and not out["complete"] and same and len(out["holders"]) == S.QUOTA["holder"] and all(p["proved"] for r in out["holders"].values() for p in r.values()))
    Path(str(f).replace(".json", "_check.json")).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print("ok:", out["ok"], {k: v for k, v in out.items() if k in ("files_as_registered", "complete", "every_seed_judged_the_same_again")})


if __name__ == "__main__":
    register() if sys.argv[1:] == ["register"] else check(sys.argv[2]) if sys.argv[1:2] == ["check"] else sys.exit(__doc__)
