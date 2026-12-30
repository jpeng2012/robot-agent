"""Where does the robot stand at the start, and what does it touch? A static look at one simulator state: no step, no command, nothing is changed.

  Look(model, robot, kitchen, objects)   the geoms concerned, by name
  Look.contacts(data)                    every contact of the robot, with its partner, place, depth; also on a state from which no step was ever made
  Look.clearance(data)                   the least distance to the kitchen and to the objects, part by part; negative only where bodies really overlap
  of_sim(sim)                            the whole record of one CounterSim after its set-up (start_diag.py now; a preflight and the workers later)
  refused(record)                        why this start must not be used: the DEPLOYED rules only (any contact, joint margin 0.080 rad). Distances are reported, never judged

Contact here means what the deployed monitor means: an entry in MuJoCo's own contact list. `overlap` says whether the bodies really overlap (distance below zero).
`depth_m` is measured between the two shapes: for two boxes MuJoCo's contact list gives only half of it (`dist_m`; seen in 3.3.1)."""
import hashlib

import mujoco
import numpy as np

START_MARGIN_RAD = 0.080                                                # p2_safe.START_MARGIN_RAD (pinned by test)
ROBOT = ("robot0", "gripper0", "mobilebase0")
SEEN_M = 0.60                                                           # how far a distance is measured; beyond it only "more than"


def solid(m, i):
    return bool(m.geom_contype[i] or m.geom_conaffinity[i])


def meets(m, a, b):
    """MuJoCo's own filter: do these two geoms collide at all?"""
    return bool((m.geom_contype[a] & m.geom_conaffinity[b]) or (m.geom_contype[b] & m.geom_conaffinity[a]))


def chain(m, i):
    """The bodies above a geom, from its own up to the world's child: which fixture it belongs to."""
    out, b = [], int(m.geom_bodyid[i])
    while b:
        out.append(m.body(b).name)
        b = int(m.body_parentid[b])
    return out


class Look:
    def __init__(self, m, kitchen, objects):
        """kitchen: names of the kitchen's geoms, as the deployed monitor counts them (CounterSim.scene_geoms). objects: {object: names of its geoms}."""
        self.m = m
        ids = {m.geom(i).name: i for i in range(m.ngeom) if m.geom(i).name}
        self.robot = [i for n, i in ids.items() if n.startswith(ROBOT) and solid(m, i)]
        self.kitchen = [ids[n] for n in kitchen]
        self.owner = {**{ids[n]: o for o, ns in objects.items() for n in ns}, **{i: "kitchen" for i in self.kitchen}, **{i: "robot" for i in self.robot}}

    def name(self, i):
        g = self.m.geom(i)
        return g.name or f"geom {i} of {self.m.body(int(self.m.geom_bodyid[i])).name}"

    def contacts(self, d):
        """[{robot, partner, kind, ...}], deepest first. kind: kitchen | robot | an object | other (floor, world: not counted by the monitor)."""
        out = []
        for k in range(d.ncon):
            c = d.contact[k]
            a, b = int(c.geom1), int(c.geom2)
            if self.owner.get(b) == "robot" and self.owner.get(a) != "robot":
                a, b = b, a
            if self.owner.get(a) != "robot":
                continue
            out.append({"robot": self.name(a), "robot_id": a, "robot_body": chain(self.m, a)[:1], "partner": self.name(b), "partner_id": b, "partner_bodies": chain(self.m, b), "kind": self.owner.get(b, "other"),
                        "dist_m": float(c.dist), "depth_m": -float(mujoco.mj_geomDistance(self.m, d, a, b, SEEN_M, None)), "overlap": bool(c.dist < 0), "counted_from_m": float(c.includemargin), "pos_world": np.array(c.pos).tolist(), "normal_world": np.array(c.frame[:3]).tolist()})
        return sorted(out, key=lambda x: x["dist_m"])

    def near(self, d, others, most=5):
        """The closest pairs (robot part, other geom), least distance first, by MuJoCo's own geometry of the colliding shapes."""
        m, best = self.m, {}
        for a in self.robot:
            for b in others:
                if not meets(m, a, b):
                    continue
                far = np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b]
                if m.geom_rbound[b] > 0 and far > min(SEEN_M, best.get(a, (SEEN_M,))[0]):
                    continue
                line = np.zeros(6)
                v = float(mujoco.mj_geomDistance(m, d, a, b, SEEN_M, line))
                if v < best.get(a, (SEEN_M,))[0]:
                    best[a] = v, b, line
        return [{"robot": self.name(a), "partner": self.name(b), "partner_bodies": chain(m, b), "dist_m": v, "from_world": line[:3].tolist(), "to_world": line[3:].tolist()} for a, (v, b, line) in sorted(best.items(), key=lambda x: x[1][0])[:most]]

    def least(self, d, others):
        x = self.near(d, others, 1)
        return x[0]["dist_m"] if x else SEEN_M

    def kitchen_digest(self, d):
        """The kitchen as it stands: shapes and places of all its colliding geoms. Equal digests, equal kitchens."""
        m, h = self.m, hashlib.sha256()
        for i in self.kitchen:
            h.update(self.name(i).encode() + np.round(np.concatenate([d.geom_xpos[i], d.geom_xmat[i], m.geom_size[i]]), 7).tobytes())
        return h.hexdigest()[:16]


def fixture(m, d, geom):
    """Pose of a kitchen geom and the state of every joint above it (doors, drawers)."""
    b, joints = int(m.geom_bodyid[geom]), []
    while b:
        joints += [{"joint": m.joint(j).name, "value": float(d.qpos[m.jnt_qposadr[j]]), "range": m.jnt_range[j].tolist()} for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])] if m.body_jntnum[b] else []
        b = int(m.body_parentid[b])
    return {"geom": m.geom(geom).name, "bodies": chain(m, geom), "type": int(m.geom_type[geom]), "size_m": m.geom_size[geom].tolist(), "pos_world": d.geom_xpos[geom].tolist(), "mat_world": d.geom_xmat[geom].tolist(), "joints": joints}


def of_sim(sim):
    """One CounterSim as it stands."""
    m, d = sim.env.sim.model._model, sim.env.sim.data._data
    L = Look(m, sim.scene_geoms, sim.ogeoms)
    q, (p, R) = np.asarray(d.qpos[sim.qadr], float), sim.eef()
    mar = np.minimum(q - sim.jrange[:, 0], sim.jrange[:, 1] - q)
    con, near = L.contacts(d), L.near(d, L.kitchen)
    things = [i for i, o in L.owner.items() if o not in ("kitchen", "robot")]
    touched = {x["partner_id"] for x in con if x["kind"] == "kitchen"} | {m.geom(x["partner"]).id for x in near}
    return {"q_rad": q.tolist(), "joint_margin_rad": mar.tolist(), "least_joint_margin_rad": float(mar.min()), "torso_m": float(d.qpos[sim.torso_adr]), "fingers_m": d.qpos[sim.fadr].tolist(), "eef_pos_skill": p.tolist(), "eef_R_skill": R.reshape(-1).tolist(),
            "eef_pos_world": d.site_xpos[sim.site].tolist(), "base_pose": sim.base_pose().tolist(), "contacts": con, "nearest_kitchen": near, "nearest_object": L.near(d, things, 3), "kitchen_digest": L.kitchen_digest(d),
            "kitchen_geoms": len(L.kitchen), "fixtures": [fixture(m, d, i) for i in sorted(touched)], "time_s": float(d.time)}


def refused(r):
    """Reasons why a start must not be used, by the deployed rules, or []."""
    out = [f"{x['robot']} touches {x['partner']} ({1000 * x['depth_m']:.1f} mm deep)" for x in r["contacts"] if x["kind"] not in ("robot", "other")]
    if not r["least_joint_margin_rad"] >= START_MARGIN_RAD:
        out.append(f"start posture {r['least_joint_margin_rad']:.3f} rad from a joint limit")
    return list(dict.fromkeys(out))
