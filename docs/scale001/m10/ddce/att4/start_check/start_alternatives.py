"""CPU only, on the geometry captured by start_diag.py: what does the start contact depend on, and can another arm posture with the SAME hand pose avoid it?

  python start_alternatives.py        reads out/att4_p2b_start, writes start_alternatives.json

No environment is built and no physics step is made: positions are set, kinematics and MuJoCo's own geometry are evaluated. Reused: the simulator's inverse kinematics
(v2_f037_worker.SimD.ik_chain with the set-up's own settings), start_check.Look, the registered planner for the grasp each scene would try first.

  1 kitchens     what differs between the 16 captured kitchens
  2 cross        every start posture in every kitchen
  3 family       all postures with the registered hand pose (the arm has one joint more than needed: a curve), followed both ways to the joint limits
  4 rule A       keep the registered posture if the deployed checks accept it; else the nearest one on the curve that is free by START_CLEAR_M
  5 drift        what the arm controller does to such a posture: it pulls the joints toward its reference posture all the time (robosuite osc.py, nullspace_torques: kp 10,
                 critically damped), whatever the hand does. First checked against the recorded motion of ATT4-P2B attempt 1
  6 branches     postures with the registered hand pose that the curve does not reach, searched from random joint positions
  7 rule B       the smallest shift of the hand's start straight away from the cabinets at which the set-up's own posture is free, and what the planner says from there
  8 paths        the least distance of the arm to everything that stands above the counter: recorded (18 trials) and predicted (all 16 scenes, the motion each would try first)
  9 loose items  the kitchen puts some things elsewhere in every scene: how close are they to where the objects stand and go?"""
import json
import sys
import types
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(HERE.parent / x) for x in ("p2b", "p2", "p1", "hand_model"))]
import p2b_bench as B  # noqa: E402
import p2b_evidence as EV  # noqa: E402
import p2b_scenes as S  # noqa: E402
import p2b_verify as V  # noqa: E402
import start_check as C  # noqa: E402

OUT = B.ROOT / "out/att4_p2b_start"
START_CLEAR_M = 0.020                                                   # the panel's own rule for a start (p2b_scenes.consider: "start too close to an object")
MARGIN = C.START_MARGIN_RAD
KP, KV = 10.0, 2 * np.sqrt(10.0)                                        # robosuite.utils.control_utils.nullspace_torques
STEP_S, SUB = 0.05, 25                                                  # one control step; the simulator's own 2 ms
SHIFT_M = 0.005


class Arm:
    """One captured configuration: the live model and state, and what ik_chain needs of a simulator."""

    def __init__(self, r):
        self.r, f = r, r["frames"]
        self.m = mujoco.MjModel.from_binary_path(str(OUT / "models" / r["model_file"]))
        self.d, z = mujoco.MjData(self.m), np.load(OUT / "models" / (r["model_file"][:-4] + ".npz"))
        self.d.qpos[:], self.d.mocap_pos[:], self.d.mocap_quat[:] = z["qpos"], z["mocap_pos"], z["mocap_quat"]
        self.qadr, self.vadr, self.fadr, self.site, self.jrange, self.q_ref = np.array(f["qadr"]), np.array(f["vadr"]), np.array(f["fadr"]), f["site"], np.array(f["jrange"]), np.array(f["q_ref"])
        self.env = types.SimpleNamespace(sim=types.SimpleNamespace(model=types.SimpleNamespace(_model=self.m), data=types.SimpleNamespace(_data=self.d)))
        self.Rt, self.t = np.array(f["to_skill"]["R"]), np.array(f["to_skill"]["t"])
        self.look = C.Look(self.m, f["kitchen"], f["objects"])
        self.things = [i for i, o in self.look.owner.items() if o not in ("kitchen", "robot")]
        self.jp, self.jr, self.M = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv)), np.zeros((self.m.nv, self.m.nv))

    def world(self, p, R):
        return self.Rt.T @ (np.asarray(p, float) - self.t), self.Rt.T @ np.asarray(R, float)

    def put(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_forward(self.m, self.d)

    def hand(self):
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, p, R):
        """The set-up's own posture for a hand pose in the skill frame (p2_safe.solve_start), or None."""
        import v2_f037_select as S37
        import v2_f037_worker as X37
        r = X37.SimD.ik_chain(self, [self.world(p, R)], q0=self.q_ref, iters=S37.IK_ITERS * 5, null=S37.IK_NULL, mass=True, tol=(0.002, 0.01))
        return np.array(r["q_end"]) if r["converged"] else None

    def margin(self, q):
        return float(np.minimum(q - self.jrange[:, 0], self.jrange[:, 1] - q).min())

    def parts(self):
        """(J, its inertia-weighted inverse, null projector) at the present state, as the operational-space controller has them."""
        mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.site)
        J = np.vstack([self.jp[:, self.vadr], self.jr[:, self.vadr]])
        mujoco.mj_fullM(self.m, self.M, self.d.qM)
        Mi = np.linalg.inv(self.M[np.ix_(self.vadr, self.vadr)])
        Jp = Mi @ J.T @ np.linalg.inv(J @ Mi @ J.T + 1e-9 * np.eye(6))
        return J, Jp, np.eye(7) - Jp @ J

    def back_to(self, p, R, q, n=20):
        """Smallest joint change that puts the hand exactly at a world pose."""
        q = np.array(q, float)
        for _ in range(n):
            self.d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            x, X = self.hand()
            e = np.concatenate([p - x, S.K.mat_to_rotvec(R @ X.T)])
            if np.abs(e).max() < 1e-7:
                break
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.site)
            J = np.vstack([self.jp[:, self.vadr], self.jr[:, self.vadr]])
            q += np.linalg.pinv(J, rcond=1e-4) @ e
        return q, float(np.abs(e).max())

    def state(self, q):
        self.put(q)
        con = self.look.contacts(self.d)
        x = self.look.near(self.d, self.look.kitchen, 1)
        return {"kitchen_m": x[0]["dist_m"] if x else C.SEEN_M, "partner": x[0]["partner"] if x else None, "part": x[0]["robot"] if x else None, "object_m": self.look.least(self.d, self.things), "margin_rad": self.margin(q),
                "self": sorted({f"{c['robot']}+{c['partner']}" for c in con if c["kind"] == "robot"}), "touches": sorted({c["partner"] for c in con if c["kind"] not in ("robot", "other")})}


def family(a, q0, step=0.02, most=400):
    """Every posture with the hand pose of q0, reached from it without leaving that pose: [(signed length along the curve, q, state)], in order. Ends at the joint limits."""
    a.put(q0)
    p, R = a.hand()
    out = [(0.0, np.array(q0), a.state(q0))]
    for sign in (1.0, -1.0):
        q, last, s = np.array(q0), None, 0.0
        for _ in range(most):
            a.put(q)
            mujoco.mj_jacSite(a.m, a.d, a.jp, a.jr, a.site)
            n = np.linalg.svd(np.vstack([a.jp[:, a.vadr], a.jr[:, a.vadr]]))[2][-1]
            n = n if (n @ last if last is not None else sign * n[int(np.argmax(np.abs(n)))]) > 0 else -n
            new, e = a.back_to(p, R, q + step * n)
            if e > 1e-5 or a.margin(new) < 0:
                break
            s, last, q = s + sign * float(np.linalg.norm(new - q)), new - q, new
            out.append((s, q.copy(), a.state(q)))
    return sorted(out, key=lambda x: x[0])


def free(x, clear):
    return not x["touches"] and not x["self"] and x["margin_rad"] >= MARGIN and x["kitchen_m"] >= clear and x["object_m"] >= clear


def drift(a, q, path):
    """The joints the controller makes of a start posture while the hand follows `path` (world poses, one per control step): the hand is held by the main task, the free
    motion obeys the null-space law. Kinematic: perfect tracking of the hand is assumed."""
    q, u, h, out = np.array(q, float), np.zeros(7), STEP_S / SUB, []
    p0, R0 = path[0]
    for p1, R1 in path[1:]:
        w = S.K.mat_to_rotvec(R1 @ R0.T)
        for k in range(SUB):
            a.d.qpos[a.qadr] = q
            mujoco.mj_kinematics(a.m, a.d)
            mujoco.mj_comPos(a.m, a.d)
            mujoco.mj_crb(a.m, a.d)
            _, Jp, N = a.parts()
            x, X = a.hand()
            f = (k + 1) / SUB
            e = np.concatenate([p0 + f * (p1 - p0) - x, S.K.mat_to_rotvec(S.K.rotvec_to_mat(f * w) @ R0 @ X.T)])
            u = N @ (u + h * (KP * (a.q_ref - q) - KV * u))
            q = q + Jp @ e + h * u
        p0, R0 = p1, R1
        out.append(q.copy())
    return np.array(out)


def branches(a, q0, tries=4000):
    """[(q, state)]: distinct postures within the joint limits with the hand pose of q0, from random starts (fixed seed)."""
    a.put(q0)
    (p, R), rng, out = a.hand(), np.random.default_rng(7), []
    for _ in range(tries):
        q, e = a.back_to(p, R, rng.uniform(a.jrange[:, 0], a.jrange[:, 1]), n=60)
        if e < 1e-6 and a.margin(q) >= 0:
            out.append(q)
    return [(q, a.state(q)) for q in out]


def above(a):
    """The kitchen's geoms that reach above the counter's surface."""
    a.d.qpos[a.qadr] = a.q_ref
    mujoco.mj_forward(a.m, a.d)
    top = max(a.d.geom_xpos[i][2] + a.m.geom_size[i][2] for i in a.look.kitchen if a.look.name(i).startswith("counter_main_main_group_top"))
    high = lambda i: a.d.geom_xpos[i][2] + np.abs(a.d.geom_xmat[i].reshape(3, 3)[2]) @ (a.m.geom_aabb[i][3:] + np.abs(a.m.geom_aabb[i][:3]))      # noqa: E731
    return [i for i in a.look.kitchen if high(i) > top + 0.005 and not a.look.name(i).startswith("counter_main_main_group_top")], top


def first_motion(a, x, kind, start, speed):
    """Hand poses (world), one per control step: still, to above the grasp, down, up, across, down, up again: the first motion this scene would try, at the speed recorded for the scripted controller."""
    import v2_f035_skill as K35
    if not S._p.get("hand"):
        S._p.update({"sim": S._Sim(), "hand": S.Boxes()})
    C_, wide = (S.Narrow if kind == "holder" else S.Strict), False
    cid, _ = S.look(x, 1, C_, wide)
    M = S.model(S._p["sim"], x, S.Told(x, 1, lambda: x["pose"]))
    st, half = M.observe(), M.told.half_h[S.TARGET]
    c = next((c for c in M.cands[0] if c["id"] == cid), M.cands[0][0])
    g = S.hm.Q.hand_pose(st[0][:2], st[0][2], half, c)
    rel = S.hm.Q.release_pose(g, st[0], M.goal[0], half)
    up = np.array([0, 0, K35.LIFT_CLEAR_M])
    way = [start, (g[0] - S.K.PREGRASP_M * g[1][:, 2], g[1]), g, (g[0] + up, g[1]), (rel[0] - K35.PRE_M * rel[1][:, 2], rel[1]), rel, (rel[0] + up, rel[1])]
    way, path = [a.world(*w) for w in way], []
    path += [way[0]] * 6
    for (p0, R0), (p1, R1) in zip(way, way[1:]):
        n = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / speed)))
        w = S.K.mat_to_rotvec(R1 @ R0.T)
        path += [(p0 + k / n * (p1 - p0), S.K.rotvec_to_mat(k / n * w) @ R0) for k in range(1, n + 1)]
    return path, cid


def closest(a, Q, geoms):
    low = None
    for k, q in enumerate(Q):
        a.put(q)
        n = a.look.near(a.d, geoms, 1)
        if n and (low is None or n[0]["dist_m"] < low["mm"] / 1000):
            low = {"mm": round(1000 * n[0]["dist_m"], 1), "step": k, "robot": n[0]["robot"], "partner": n[0]["partner"]}
    return low or {"mm": f"more than {1000 * C.SEEN_M:.0f}"}


def recorded():
    """{label: (columns, model)} of ATT4-P2B attempt 1."""
    return V.paths(B.ROOT / "out/att4_p2b", 0)[0]


def main():
    rows = {r["configuration"]: r for r in map(json.loads, (OUT / "starts.jsonl").read_text().splitlines()) if "configuration" in r}
    scenes = {x["scene"]["seed"]: (x["kind"], x["scene"]) for x in B.selected()}
    name = lambda k, s: f"{s}|alone" if k == "alone" else f"{s}|scene"      # noqa: E731
    arms = {s: Arm(rows[name(k, s)]) for s, (k, _) in scenes.items()}
    q0 = {s: np.array(rows[name(k, s)]["q_rad"]) for s, (k, _) in scenes.items()}
    out = {"schema": "att4.start.alternatives.v1", "start_clear_m": START_CLEAR_M, "margin_rad": MARGIN}
    # 1 and 2
    place = {}
    for s, a in arms.items():
        a.put(q0[s])
        place[s] = {a.look.name(i): np.concatenate([a.d.geom_xpos[i], a.d.geom_xmat[i], a.m.geom_size[i]]) for i in a.look.kitchen}
    span = {n: float(np.ptp([p[n] for p in place.values()], axis=0).max()) for n in next(iter(place.values()))}
    out["kitchens"] = {"geoms": len(span), "that_differ": sorted({n.split("_main")[0] for n, v in span.items() if v > 1e-6}), "cabinets_and_counters_differ_by_m": max(v for n, v in span.items() if n.startswith(("cab_", "counter")))}
    out["cross"] = {}
    for s, a in arms.items():
        got = {t: a.state(q)["touches"] for t, q in q0.items()}
        out["cross"][s] = {t: [x for x in v if not x.startswith(("p2b", "f055", "f0", "ice", "sugar", "cookie"))] for t, v in got.items() if v}
    print("kitchens", out["kitchens"], "\ncross", out["cross"], flush=True)
    # 3 and 4
    out["family"], chosen = {}, {}
    for s, a in arms.items():
        F = family(a, q0[s])
        ok = [x for x in F if free(x[2], START_CLEAR_M)]
        touch = [x for x in F if not x[2]["touches"] and not x[2]["self"] and x[2]["margin_rad"] >= MARGIN]
        base = next(x for x in F if x[0] == 0.0)[2]
        keep = not C.refused({"contacts": a.look.contacts(a.d) if a.put(q0[s]) is None else [], "least_joint_margin_rad": base["margin_rad"]})
        pick = (0.0, q0[s], base) if keep else min(ok, key=lambda x: (abs(x[0]), x[0]), default=None)
        chosen[s] = pick
        out["family"][s] = {"kind": scenes[s][0], "postures": len(F), "from": round(F[0][0], 3), "to": round(F[-1][0], 3), "registered": base, "accepted_as_it_is": keep, "without_contact": len(touch), "free_by_20_mm": len(ok), "best_kitchen_m": max(x[2]["kitchen_m"] for x in F if x[2]["margin_rad"] >= MARGIN and not x[2]["self"]),
                            "nearest_without_contact_rad": min((abs(x[0]) for x in touch), default=None), "rule_A": None if pick is None else {"length_rad": pick[0], "largest_joint_change_rad": float(np.abs(pick[1] - q0[s]).max()), "q_rad": pick[1].tolist(), **pick[2]}}
        print("family", s, json.dumps(out["family"][s], default=float)[:420], flush=True)
    # 5: is the drift model right? the recorded hand path in, the recorded joints out
    rec, out["drift_model"] = recorded(), {}
    for label, (z, st) in rec.items():
        s = 760000 + int(label.rsplit("|", 1)[1]) - 1
        if "scripted:full" not in label:
            continue
        a, n = arms[s], 60
        Q = drift(a, z["qpos_arm"][0], [(z["grip_pos"][k], z["grip_mat"][k].reshape(3, 3)) for k in range(n + 1)])
        a.put(z["qpos_arm"][0])
        flat = np.abs(z["qpos_arm"][1:n + 1] - z["qpos_arm"][0]).max()
        out["drift_model"][label] = {"steps": n, "largest_joint_error_rad": float(np.abs(Q - z["qpos_arm"][1:n + 1]).max()), "largest_joint_motion_rad": float(flat)}
    print("drift model", out["drift_model"], flush=True)
    out["drift"] = {}
    for s, pick in chosen.items():
        if pick is None or pick[0] == 0.0:
            continue
        a = arms[s]
        a.put(q0[s])
        here = a.hand()
        Q = drift(a, pick[1], [here] * 41)
        D = [a.state(q) for q in Q]
        out["drift"][s] = {"hand held at the start pose": {"kitchen_mm_after_step": {k: round(1000 * D[k - 1]["kitchen_m"], 1) for k in (1, 2, 3, 5, 8, 10, 15, 20, 30, 40)}, "first_contact_at_step": next((k + 1 for k, x in enumerate(D) if x["touches"]), None), "left_of_the_change": {k: round(float(np.linalg.norm(Q[k - 1] - q0[s]) / np.linalg.norm(pick[1] - q0[s])), 3) for k in (5, 10, 20, 40)}}}
        # the hand goes straight to 60 mm above the registered grasp at the speed the scripted controller had in the recorded trials, after the five still steps
        k, x = scenes[s]
        S._p.update({"sim": S._Sim(), "hand": S.Boxes()}) if not S._p.get("hand") else None
        cid, _ = S.look(x, 1, S.Strict)
        M = S.model(S._p["sim"], x, S.Told(x, 1, lambda: x["pose"]))
        st = M.observe()
        g = S.hm.Q.hand_pose(st[0][:2], st[0][2], M.told.half_h[S.TARGET], next(c for c in M.cands[0] if c["id"] == cid))
        zr, _ = rec["alone|cell:scripted:full:true|1"]
        v = np.linalg.norm(np.diff(zr["grip_pos"][5:25], axis=0), axis=1)
        gp, gR = a.world(np.asarray(g[0]) + [0, 0, 0.06], g[1])
        L, path, went = float(np.linalg.norm(gp - here[0])), [here] * 6, 0.0
        turn = S.K.mat_to_rotvec(gR @ here[1].T)
        for q in range(60):
            went = min(L, went + float(v[min(q, len(v) - 1)]))
            path.append((here[0] + (gp - here[0]) * went / L, S.K.rotvec_to_mat(turn * went / L) @ here[1]))
        for what, start in (("rule A posture, moving to the grasp", pick[1]), ("registered posture, moving to the grasp", q0[s])):
            D = [a.state(q) for q in drift(a, start, path)]
            out["drift"][s][what] = {"kitchen_mm_after_step": {k: round(1000 * D[k - 1]["kitchen_m"], 1) for k in (1, 2, 3, 5, 6, 8, 10, 12, 15, 20, 30, 50)}, "least_mm": round(1000 * min(x["kitchen_m"] for x in D), 1), "steps_in_contact": [k + 1 for k, x in enumerate(D) if x["touches"]]}
    print("drift", json.dumps(out["drift"]), flush=True)
    # 6
    out["branches"] = {}
    for s in [s for s, pick in chosen.items() if pick is None]:
        F = [q for _, q, _ in family(arms[s], q0[s])]
        got = branches(arms[s], q0[s])
        off = [x for x in got if min(np.linalg.norm(x[0] - q) for q in F) > 0.05]
        out["branches"][s] = {"solutions_within_limits": len(got), "off_the_curve": len(off), "without_contact_and_margin": sum(not x["touches"] and not x["self"] and x["margin_rad"] >= MARGIN for _, x in got), "best_kitchen_mm": round(1000 * max(x["kitchen_m"] for _, x in got), 1),
                              "largest_kitchen_mm_without_self_contact": round(1000 * max((x["kitchen_m"] for _, x in got if not x["self"]), default=-9), 1)}
    print("branches", out["branches"], flush=True)
    # 7
    out["rule_B"], begins = {}, {s: S.start_pose(x) for s, (_, x) in scenes.items()}
    for s, (k, x) in scenes.items():
        if chosen[s] is not None and chosen[s][0] == 0.0:
            continue
        a, (p, R), tried = arms[s], S.start_pose(x), []
        for n in range(0, 41):
            q = a.solve(np.asarray(p) - [n * SHIFT_M, 0, 0], R)
            tried.append({"shift_mm": round(1000 * n * SHIFT_M), **(a.state(q) if q is not None else {"kitchen_m": None, "touches": ["no posture"]}), "q_rad": None if q is None else q.tolist()})
            tried[-1]["free"] = q is not None and free(tried[-1], START_CLEAR_M)
            if tried[-1]["free"]:
                break
        moved = {**x, "start": {**x["start"], "pos": [x["start"]["pos"][0] - tried[-1]["shift_mm"] / 1000, *x["start"]["pos"][1:]]}}
        if not S._p.get("hand"):
            S._p.update({"sim": S._Sim(), "hand": S.Boxes()})
        looks = {w: {c.__name__: S.look(y, 1, c)[0] for c in (S.Strict, S.Narrow)} for w, y in (("registered", x), ("shifted", moved))}
        out["rule_B"][s] = {"no_contact_from_mm": next((t["shift_mm"] for t in tried if not t["touches"]), None), "free_by_20_mm_from_mm": tried[-1]["shift_mm"] if tried[-1]["free"] else None, "new_start_pos": moved["start"]["pos"], "first_grasp": looks, "tried": tried}
        begins[s], q0[s] = S.start_pose(moved), np.array(tried[-1]["q_rad"])
        print("rule B", s, {k: v for k, v in out["rule_B"][s].items() if k != "tried"}, [(t["shift_mm"], round(1000 * t["kitchen_m"], 1)) for t in tried], flush=True)
    # 8 and 9
    out["recorded_paths"], out["predicted_paths"], out["loose_items"] = {}, {}, {}
    v = float(np.percentile(np.linalg.norm(np.diff(rec["alone|cell:scripted:full:true|1"][0]["grip_pos"][5:40], axis=0), axis=1), 75))
    for label, (z, st) in rec.items():
        a = arms[760000 + int(label.rsplit("|", 1)[1]) - 1]
        out["recorded_paths"][label] = closest(a, z["qpos_arm"][::2], above(a)[0])
    for s, (k, x) in scenes.items():
        a = arms[s]
        G, top = above(a)
        path, cid = first_motion(a, x, k, begins[s], v)
        out["predicted_paths"][s] = {"kind": k, "grasp": cid, "steps": len(path) - 1, **closest(a, drift(a, q0[s], path), G)}
        loose = [i for i in G if not a.look.name(i).startswith(("cab", "counter", "wall", "hood", "micro", "window", "stack", "fridge"))]
        a.put(q0[s])
        spots = {**{o: pose[:2] for o, pose in x["pose"].items()}, "destination": x["dest"]["xy"]}
        near = [(float(np.linalg.norm(a.d.geom_xpos[i][:2] - a.world([*xy, 0.8], np.eye(3))[0][:2]) - a.m.geom_rbound[i]), a.look.name(i), o) for i in loose for o, xy in spots.items()]
        out["loose_items"][s] = [round(1000 * min(near)[0]), *min(near)[1:]]
    print("speed m/step", v, "\nrecorded", json.dumps(out["recorded_paths"]), "\npredicted", json.dumps(out["predicted_paths"]), "\nloose", json.dumps(out["loose_items"]), flush=True)
    (HERE / "start_alternatives.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
