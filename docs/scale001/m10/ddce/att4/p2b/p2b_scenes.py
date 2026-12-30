"""ATT4-P2B: the scenes, what is physically possible in them, and what each planner decides (CPU; nothing is stepped).

  holder   a 16 mm wide cube in the pocket of a thick-walled holder (an octagonal block with a hole, a fixture with known shape), pocket radius drawn at
           random. Candidate cases of a missing action.
  blocks   the same cube with one of four existing objects on each side. For the deployed grasps the open hand is blocked; turned, it goes between the
           blocks, and they can be put aside. It LOOKS like a missing action and is not: the decoy.
  roomy    a holder wide enough for the open hand: nothing is missing.
  alone    the cube on the bare counter: can the learned skill handle it at all, and what do the hand's opening and the shown finger reading each change?

  Real            TRUTH, never read by an arm: the simulator's own shapes. The exclusion itself (can a fully open hand stand at any grasp?) is in p2b_exclude.py
  Told            the planner's only input: truth plus errors the system's own estimator made
  Strict, Narrow  contract H for every move; contract N for the cube

  python p2b_scenes.py dev | select        the registered rule on development seeds (p2b_dev.json) / on the evaluation seeds, once (p2b_selected.json)

RULE. Seeds are taken in order. Every seed taken is logged with what became of it, its layout tries and, if a planner refused, the count of grasp candidates per
reason. (Seeds computed ahead by parallel workers but not taken are not used or counted.) All kinds: the arm can stand at its start, the open hand 20 mm clear.
  holder  (1) TRUTH, unrounded: the best fully open hand found anywhere in the declared family (p2b_exclude.py) overlaps by at least 2 mm; within the search's
          own uncertainty of that the seed is undecided and not used; (2) a proof that no pose of the family is free of overlap, at the nominal opening and at the
          least opening the existing action was ever measured at; (3) contract N allows the narrow grasp in all 3 looks. First 4.
  blocks  (1) the same 2 mm for the grasps the deployed list offers, with their execution tolerance. First 2. Whether a wider search or clearing the way
          succeeds is not looked at.
  roomy   contract H allows a deployed grasp in all 3 looks. First 2.
  alone   contracts H and N allow the cube in the first look. First 8.
The looks of the selection are those of the trials: a kept scene is one in which the narrow grasp may be tried. It says nothing about other looks."""
import collections
import contextlib
import json
import math
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p2"), str(HERE.parent / "p1"), str(HERE.parent / "hand_model")]
import numpy as np  # noqa: E402
import p2_bench as B2  # noqa: E402
import p2_model as M  # noqa: E402
import hm_study as ST  # noqa: E402

hm, K, K35 = M.hm, M.hm.K, M.hm.K35
TARGET, HOLDER, BLOCKS = "slim_cube", "holder", ("ice_cube_m", "cookie_dough", "ice_cube_m_b", "ice_cube_l")
OBJECTS = {"holder": (TARGET, HOLDER), "roomy": (TARGET, HOLDER), "blocks": (TARGET, *BLOCKS), "alone": (TARGET,)}
SCALE = (0.53, 0.53, 1.0)                                               # of the simulator's 30 mm ice cube: 15.3 x 16.0 x 29.0 mm
ST.HALF[TARGET], ST.HALF_H[TARGET] = 0.0080, 0.0144
R0, WALL0, HOLDER_H = 0.055, 0.0125, 0.034                              # the holder's model file: pocket radius (to the flat walls), half wall thickness, height; radius and wall are scaled together
OVERLAP_MM = 2.0                                                        # least overlap of the best open hand for "physically obstructed"
KINDS = ("alone", "holder", "blocks", "roomy")
DEV = {"alone": 680000, "holder": 681000, "blocks": 690000, "roomy": 695000}
EVAL = {"alone": 760000, "holder": 700000, "blocks": 720000, "roomy": 750000}      # first seeds; every one unused before
QUOTA, MAX_DRAWS = {"alone": 8, "holder": 4, "blocks": 2, "roomy": 2}, 10000
POCKET_M, ROOMY_M, FACE_M = (0.046, 0.058), (0.072, 0.080), (0.050, 0.068)         # uniform: pocket radius; the same, roomy; distance to each block's face
OFF_CENTRE_M = 0.006                                                    # the cube stands anywhere within this of the pocket's centre
EDGE_X, SIDE_Y = -0.080, 0.300                                          # the clear counter in the skill frame: front edge at -0.09 (layout 1: counter_main), sides at +-0.32
DEST_GAP_M = 0.070                                                      # least distance of the destination from any outline
ERRORS = HERE / "p2b_errors.json"
GRID_M = (0.016, 0.020, 0.024, 0.028, 0.032, 0.036)                     # openings the standard gripper commands reach: whole 4 mm steps from open
SIDE_M = 0.007                                                          # least room per side between finger and object (contract A)
REPEATS = (1, 2, 3)


# ------------------------------------------------------------------ the holder
def half_wall(r):
    return WALL0 * r / R0


def outline(r):
    """Radius of the circle around the holder."""
    return (r + 2 * half_wall(r)) / math.cos(math.pi / 8)


def walls(r, half_h, pose):
    """The holder as eight boxes, in the form the clearance checks take neighbours in: (name, kind, half thickness, half height, x, y, yaw)."""
    t, out = half_wall(r), []
    for k in range(8):
        a = pose[2] + k * math.pi / 4
        out.append((HOLDER, ("wall", (r + 2 * t) * math.tan(math.pi / 8)), t, half_h, pose[0] + (r + t) * math.cos(a), pose[1] + (r + t) * math.sin(a), a))
    return out


def model_xml():
    """The holder's model file: the same eight boxes, once to touch and once to see."""
    box = "".join(f'<geom {c} type="box" pos="{(R0 + WALL0) * math.cos(a):.6f} {(R0 + WALL0) * math.sin(a):.6f} 0" euler="0 0 {a:.6f}" size="{WALL0} {(R0 + 2 * WALL0) * math.tan(math.pi / 8):.6f} {HOLDER_H / 2}"/>\n        '
                  for c in ('group="0" rgba="0.5 0 0 0.5" density="100" friction="0.95 0.3 0.1"', 'group="1" rgba="0.55 0.45 0.35 1" contype="0" conaffinity="0" mass="0"') for a in (k * math.pi / 4 for k in range(8)))
    o = outline(R0)
    return f"""<mujoco model="holder">
  <compiler angle="radian"/>
  <asset/>
  <worldbody>
    <body>
      <body name="object">
        {box}<geom name="reg_bbox" type="box" pos="0 0 0" size="{o:.6f} {o:.6f} {HOLDER_H / 2}" group="1" rgba="0 1 0 0" contype="0" conaffinity="0" mass="0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


class _Walls:
    def _solid(self, k, o, pos, R):
        if not isinstance(o[0], tuple):
            return super()._solid(k, o, pos, R)
        i, half = self.box[k], np.array([o[1], o[0][1], o[2]])
        self.m.geom_size[i], self.m.geom_rbound[i] = half, float(np.linalg.norm(half))
        self._put(i, pos, R)
        return i


class Boxes(_Walls, M.Boxes):
    """Contract H's three-box hand, which can also be asked about a wall."""


class _RealHand(_Walls, hm.Hand):
    """The simulator's own hand hulls, the same."""


# ------------------------------------------------------------------ the scene
def draw(kind, seed):
    """One scene, or None if no layout is found. Nothing about the outcome enters the draw."""
    r = np.random.default_rng([4242, KINDS.index(kind), int(seed)])
    base = K35.sample_scene(int(seed), zone=False)
    s = {"kind": kind, "seed": int(seed), "start": base["start"], "grasp": base["grasp"]}
    for tries in range(1, 5001):
        x, y, yaw = r.uniform(-0.04, 0.10), r.uniform(-0.15, 0.15), float(r.uniform(-math.pi, math.pi))
        pose, clear = {TARGET: (float(x), float(y), yaw)}, []
        if kind in ("holder", "roomy"):
            s["pocket_m"] = float(r.uniform(*(POCKET_M if kind == "holder" else ROOMY_M)))
            q, a = OFF_CENTRE_M * math.sqrt(r.uniform()), r.uniform(-math.pi, math.pi)
            pose[HOLDER] = (float(x + q * math.cos(a)), float(y + q * math.sin(a)), float(r.uniform(-math.pi, math.pi)))
            clear = [(pose[HOLDER], outline(s["pocket_m"]))]
        elif kind == "blocks":
            order, d = [BLOCKS[k] for k in r.permutation(4)], r.uniform(*FACE_M, 4)
            for k, n in enumerate(order):
                a = yaw + k * math.pi / 2
                pose[n] = (float(x + (d[k] + ST.HALF[n]) * math.cos(a)), float(y + (d[k] + ST.HALF[n]) * math.sin(a)), yaw)
            s["face_mm"], clear = {n: round(1000 * float(v), 1) for n, v in zip(order, d)}, [(pose[n], ST.radius(n)) for n in BLOCKS]
        dest = [float(r.uniform(*K35.DEST_X)), float(r.uniform(*K35.DEST_Y))]
        if all(p[0] - o >= EDGE_X and abs(p[1]) + o <= SIDE_Y and math.hypot(dest[0] - p[0], dest[1] - p[1]) >= o + DEST_GAP_M for p, o in clear) and math.hypot(dest[0] - x, dest[1] - y) >= K35.MIN_TRANSPORT_M:
            return {**s, "layout_tries": tries, "pose": pose, "dest": {"xy": dest, "yaw": float(r.uniform(-K35.DEST_YAW, K35.DEST_YAW)), "radius_m": K35.REGION_RADIUS_M}}
    return None


def start_pose(s):
    """The hand's start pose, as v2_f045_worker.reset builds it."""
    st = s["start"]
    return np.asarray(st["pos"], float), K.rz(st["yaw"]) @ K.rotvec_to_mat([st["tilt"][0], st["tilt"][1], 0.0]) @ hm.Q.R_DOWN


# ------------------------------------------------------------------ truth: can an open hand stand at the cube at all? (label only)
class Real:
    """The simulator's own collision hulls of hand and blocks (p2b_hulls.json: the shapes ATT4-P1 recorded); the holder is eight boxes in the simulator too."""

    def __init__(self):
        import mujoco
        from robosuite.utils.mjcf_utils import xml_path_completion
        self.mj, sp = mujoco, mujoco.MjSpec.from_file(xml_path_completion("grippers/panda_gripper.xml"))
        hulls = json.loads((HERE / "p2b_hulls.json").read_text())["objects"]
        for o in BLOCKS:
            for k, v in enumerate(hulls[o.removesuffix("_b")]["hulls"]):
                sp.add_mesh(name=f"{o}.{k}", uservert=np.array(v).reshape(-1))
                sp.worldbody.add_geom(name=f"{o}.{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{o}.{k}")
        self.m = sp.compile()
        self.d, self.hand = mujoco.MjData(self.m), _RealHand()
        name = {self.m.geom(i).name: i for i in range(self.m.ngeom)}
        self.hand_ids = [name[self.hand.m.geom(i).name] for i in self.hand.hand_ids]
        self.block = {o: [i for n, i in name.items() if n.rsplit(".", 1)[0] == o] for o in BLOCKS}

    def _put(self, i, p, R):
        self.d.geom_xpos[i], self.d.geom_xmat[i] = p, np.asarray(R).reshape(9)

    def place(self, s):
        q, self.on, self.walls = np.zeros(9), [], None
        if HOLDER in s["pose"]:
            self.walls = self.hand.neighbours(walls(s["pocket_m"], HOLDER_H / 2, s["pose"][HOLDER]))
        for o in (b for b in BLOCKS if b in s["pose"]):
            x, y, yaw = s["pose"][o]
            p, R = np.array([x, y, hm.TABLE_Z + ST.HALF_H[o]]), K.rz(yaw)
            for i in self.block[o]:                                     # a compiled mesh is stored about its own centre: add that offset back
                k = self.m.geom_dataid[i]
                self.mj.mju_quat2Mat(q, self.m.mesh_quat[k])
                self._put(i, p + R @ self.m.mesh_pos[k], R @ q.reshape(3, 3))
                self.on.append(i)

    def clear(self, p, R, w):
        if self.walls is not None:
            return self.hand.hand_clear(p, R, w, self.walls)[0]
        low = hm.MAXD
        for i, (_, lp, lR) in zip(self.hand_ids, self.hand.local(w)):
            self._put(i, p + R @ lp, R @ lR)
            low = min([low, *(self.mj.mj_geomDistance(self.m, self.d, i, j, hm.MAXD, None) for j in self.on)])
        return low


RAISED_M = 0.006


# ------------------------------------------------------------------ what the planner is told
_rows = {}


def errors(s, repeat, look, rows="rows"):
    """{object: (dx, dy, dyaw)} for one look, and the sizes' errors {object: (half width, half height)}, which stay the same through a repeat. Each is one recorded
    look at the most similar object (p2b_errors.json) with a random direction. For the holder the first size error is that of the pocket's radius, either sign."""
    if not _rows:
        _rows.update(json.loads(ERRORS.read_text()))
    seed = [int(s["seed"]), KINDS.index(s["kind"]), int(repeat)]
    r, z = np.random.default_rng([4343, *seed, int(look)]), np.random.default_rng([4344, *seed])
    e, size = {}, {}
    for o in OBJECTS[s["kind"]]:
        R = _rows[rows]["ice_cube_s" if o == TARGET else "ice_cube_l" if o == HOLDER else o.removesuffix("_b")]
        x, y, a = R[r.integers(len(R))], R[z.integers(len(R))], r.uniform(-math.pi, math.pi)
        e[o] = (x[0] * math.cos(a), x[0] * math.sin(a), float(x[1] * r.choice((-1, 1))))
        size[o] = (float(y[2] * (z.choice((-1, 1)) if o == HOLDER else 1)), y[3])
    return e, size


def _near(yaw, ref, period=math.pi / 2):
    return yaw + period * round((ref - yaw) / period)


class Told:
    """The planner's only source of poses and sizes: the truth it is given plus the registered error of this repeat and look."""

    def __init__(self, s, repeat, truth, objects=None, rows="rows"):
        self.s, self.repeat, self.truth, self.objs, self.looks, self.rows = s, repeat, truth, list(objects or OBJECTS[s["kind"]]), 0, rows
        _, z = errors(s, repeat, 0, rows)
        self.half_h = {o: (HOLDER_H / 2 if o == HOLDER else ST.HALF_H[o]) + z[o][1] for o in self.objs}
        self.pocket = s["pocket_m"] + z[HOLDER][0] if HOLDER in self.objs else None
        self.rest_z = [0.8 + self.half_h[o] for o in self.objs]
        self.rad = [outline(self.pocket) if o == HOLDER else ST.radius(o, ST.HALF[o] + z[o][0]) for o in self.objs]
        self.goal_yaw = [s["pose"][o][2] + (s["dest"]["yaw"] if o == TARGET else 0.0) for o in self.objs]
        half = {o: (outline(self.pocket) if o == HOLDER else ST.HALF[o] + z[o][0]) for o in self.objs}
        self.geometry = {o: {"half": [half[o], half[o], self.half_h[o]], "rest_z": 0.8 + self.half_h[o]} for o in self.objs}      # v2_f051_worker.VisSim.set_geometry's form

    def __call__(self):
        e, _ = errors(self.s, self.repeat, self.looks, self.rows)
        self.looks += 1
        t = self.truth()
        return [(t[o][0] + e[o][0], t[o][1] + e[o][1], t[o][2] + e[o][2] if o != HOLDER and ST.kind(o) != "box" else _near(t[o][2] + e[o][2], self.goal_yaw[j], math.pi / 4 if o == HOLDER else math.pi / 2))
                for j, o in enumerate(self.objs)]


# ------------------------------------------------------------------ planning
def turned(existing):
    """More goals for the same open-hand grasp of the cube, 44 in all: every 15 degrees between its faces, both hand yaws, at the deployed height and 6 mm higher
    (where the palm has more room), and the faces themselves raised. An existing action with another goal."""
    import v2_f039_bench as Bn
    c0 = existing[0]
    return [{**Bn._cand("yaw", math.radians(d), f, 0.0, c0["height_m"] + up), "turned": True} for up in (0.0, RAISED_M) for f in (0, 1) for d in range(0, 180, 15) if up or d % 90]


class _Sim:
    """What the prediction model reads of a simulator, without one: frames, grasp candidates for the TOLD sizes, and the arm's kinematics."""
    arm = None

    def __init__(self):
        import v2_f039_bench as Bn
        import v2_f041_bench as R41
        if _Sim.arm is None:
            _Sim.arm = hm.Q.Arm()
        self.R_down, self.closing_angle = hm.Q.R_DOWN, hm.Q.CLOSING_ANGLE
        self.close_hand = hm.Q.R_DOWN.T @ np.array([math.cos(self.closing_angle), math.sin(self.closing_angle), 0.0])
        self.geometry = None

    def set_geometry(self, geometry):
        import v2_f039_bench as Bn
        self.geometry = geometry
        for o, g in (geometry or {}).items():
            h = g["half"]
            Bn.OBJECTS["p2b:" + o] = {"shape": "cylinder", "radius": h[0], "half_h": h[2], "split": "p2b"} if o == HOLDER or ST.kind(o) == "cylinder" else {"shape": "box", "half": list(h), "split": "p2b"}

    def radius(self, o):
        h = self.geometry[o]["half"]
        return h[0] if o == HOLDER or ST.kind(o) == "cylinder" else h[0] * math.sqrt(2)

    def cands(self, o, expanded=True):
        import v2_f039_bench as Bn
        import v2_f041_bench as R41
        cs = Bn.candidates("p2b:" + o, 0)
        out = cs + R41.expand("p2b:" + o, cs) if o != HOLDER else []
        return [dict(c) for c in out + (turned(out) if o == TARGET else [])]

    def ik_chain(self, waypoints, q0=None, **kw):
        kw.pop("mass", None)
        return self.arm.ik(waypoints, self.arm.q_ref if q0 is None else q0, **kw)


def model(sim, s, told, wide=False):
    """The deployed prediction model (v2_f048_worker.UModel) with the told sizes. Only the cube has to end somewhere. wide: with the turned grasps."""
    import v2_f048_worker as G
    sim.set_geometry(told.geometry)                                     # grasp candidates and, in the live simulator, the placement height follow the told sizes too
    t = {"id": f"{s['kind']}_{s['seed']}", "seed": s["seed"], "objects": list(told.objs), "yaw": [s["pose"][o][2] for o in told.objs], "kind": "p2b",
         "dest": [s["dest"] if o == TARGET else {"xy": list(s["pose"][o][:2]), "yaw": 0.0, "radius_m": K35.REGION_RADIUS_M} for o in told.objs]}
    m = G.UModel(sim, t, told)
    m.rad, m._f052, sat = list(told.rad), types.SimpleNamespace(obstacles=[]), m.satisfied
    m.cands = [[c for c in cs if wide or not c.get("turned")] for cs in m.cands]
    m.satisfied, m.told = (lambda i, st: True if i else sat(0, st)), told  # a block that was put aside may stay there
    return m


class Strict(B2.HeightAware):
    """Contract H's check for EVERY move, also one the deployed check accepts: the deployed rectangle reaches 58 mm to the side and the real open hand 59.6.
    `ok` then holds every accepted move, and each runs under the live guard. `tally`: what became of the grasp candidates of the last move asked for."""
    start = None

    def __init__(self, m, hand=None):
        super().__init__(m, hand or Boxes())
        self.tally = {}

    @contextlib.contextmanager
    def from_here(self, pose):
        """The next move is chosen from where the hand is now, the way in included, instead of from straight above the object."""
        held, self.start, self.memo = self.memo, pose, {}
        try:
            yield
        finally:
            self.start, self.memo = None, held

    def solids(self, i, st):
        out = [x for x in super().solids(i, st) if x[0] != HOLDER]
        if HOLDER in self.m.objs and self.m.objs[i] != HOLDER:
            out += walls(self.m.told.pocket, self.m.told.half_h[HOLDER], st[self.m.objs.index(HOLDER)])
        return out

    def option(self, i, st, tgt, checked=True):
        import v2_f048_worker as G
        m, src, best = self.m, st[i], (-math.inf, None)
        n = self.tally = {"candidates": len(m.cands[i]), "too close": 0, "no path or opening": 0, "joint margin": 0, "best_mm": None, "limited_by": None}
        if not checked or m.objs[i] == HOLDER or np.hypot(tgt[0] - src[0], tgt[1] - src[1]) < K35.MIN_TRANSPORT_M:
            return None
        m.nodes += 1                                                    # the deployed check counts these; its search limit goes on holding
        solids = self.solids(i, st)
        for c in m.cands[i]:                                            # the deployed order: the first candidate that passes
            k = (int(i), c["id"], tuple(float(v) for v in src[:3]), tuple(float(v) for v in tgt[:3]), repr(solids))
            low, x = self.memo.get(k) or self.memo.setdefault(k, self.clear(i, src, tgt, c, solids))
            if low < B2.H["clear_m"]:
                n["no path or opening" if low == -math.inf else "too close"] += 1
                if low > best[0]:
                    best = (low, x)
                    n["best_mm"], n["limited_by"] = round(1000 * low, 1), min((v[0], f"{p}: {v[2]} to {v[1]}") for p, v in x.items())[1]
                continue
            if m.margin(i, src, tgt, c) < G.S37.CHAIN_MARGIN_RAD:
                n["joint margin"] += 1
                continue
            self.ok[self.key(i, src, tgt, c["id"])] = (c, solids)
            self.log.append({"object": int(i), "candidate": c["id"], "clearance_mm": {p: [round(1000 * v[0], 1), v[1], v[2]] for p, v in x.items()}})
            return c["id"]
        return None

    def opening(self, i):
        return hm.FULL

    def clear(self, i, src, tgt, c, solids, start=None):
        """Contract H's whole-path check at the opening of this move, the finger motions at its ends, and before both the hand exactly at the grasp and at the
        release: if one of those falls short, the rest is not computed. The path itself ends its approach within 4 mm of the grasp, so this can only be stricter (tests)."""
        start, w = self.start if start is None else start, self.opening(i)
        if w is None:
            return -math.inf, "no reachable opening for this object"
        own, Q = self.own(i), hm.Q
        if not self.M.finite(own[1:], src[:3], tgt[:3], *(x[2:] for x in solids)):
            return -math.inf, "an input is not a number"
        g, nb = Q.hand_pose(src[:2], src[2], own[2], c), self.hand.neighbours(solids)
        for name, (p, R) in {"approach": g, "retreat": Q.release_pose(g, src, tgt, own[2])}.items():
            d = self.hand.hand_clear(p, R, w, nb)
            if d[0] < B2.H["clear_m"]:
                return d[0], {name: d}
        try:
            x = self.M.clearance(self.hand, own, src, tgt, c, solids, w=w, start=start)
        except ValueError as e:
            return -math.inf, str(e)
        x.update(self.sweeps(own, src, tgt, c, w, nb, start))
        low = min(v[0] for v in x.values())
        return (low, x) if math.isfinite(low) else (-math.inf, "clearance is not a number")

    def _fingers(self, pose, a, b, nb):
        """Least clearance while the fingers go from `a` to `b` at one pose, every 2 mm or closer."""
        return min((self.hand.hand_clear(*pose, w, nb) for w in np.linspace(a, b, max(2, math.ceil(abs(b - a) / 0.002) + 1))), key=lambda v: v[0])

    def way_up(self, pose, w, nb):
        """From `pose` straight up with the opening `w` to the height at which contract A lets the fingers open, and opening there: what the hand does after a narrow
        move, finished or failed."""
        import p1_actions as AC
        p, R = np.asarray(pose[0], float), np.asarray(pose[1], float)
        top = hm.TABLE_Z + AC.TALLEST_M + 0.010 + float(np.abs(R[2]) @ np.array(AC.TIP_EXTENT_M))
        zs = np.linspace(p[2], max(top, p[2]), max(2, math.ceil(max(top - p[2], 0.0) / 0.004) + 1))
        rise = min((self.hand.hand_clear(np.array([p[0], p[1], z]), R, w, nb) for z in zs), key=lambda v: v[0])
        return min(rise, self._fingers((np.array([p[0], p[1], zs[-1]]), R), w, hm.FULL, nb), key=lambda v: v[0])

    def sweeps(self, own, src, tgt, c, w, nb, start):
        """The finger motions the path itself does not contain: in to `w` at the start, closing at the grasp, opening at the release, the way up and full opening."""
        g = hm.Q.hand_pose(src[:2], src[2], own[2], c)
        rel, held = hm.Q.release_pose(g, src, tgt, own[2]), min(own[1], w)
        out = {"closing": self._fingers(g, w, held, nb), "opening": self._fingers(rel, held, w, nb)}
        if w < hm.FULL:
            if start is not None:
                out["narrowing"] = self._fingers((np.asarray(start[0], float), np.asarray(start[1], float)), hm.FULL, w, nb)
            out["way up"] = self.way_up((rel[0] - K35.RETREAT_M * rel[1][:, 2], rel[1]), w, nb)
        return out


class Narrow(Strict):
    """Contract N in the planner: the CUBE only, with the opening held at the smallest reachable width that leaves SIDE_M on both sides, if the whole
    path at that width keeps contract H's 10 mm. Nothing else is ever grasped narrowly. Same boxes, path, estimates and joint margin as contract H."""

    def opening(self, i):
        w = self._shape(i)[1] + SIDE_M
        return next((g for g in GRID_M if g >= w - 1e-9), None) if self.m.objs[i] == TARGET else None


# ------------------------------------------------------------------ the registered selection
_p = {}


def look(s, repeat, C, wide=False, pose=None):
    """One planner's decision on the first look of a repeat, from the start pose: (candidate or None, record)."""
    m = model(_p["sim"], s, Told(s, repeat, lambda: s["pose"]), wide)
    st = m.observe()
    with C(m, _p["hand"]) as X, X.from_here(pose or start_pose(s)):
        cid = m.option(0, st, m.goal[0])
        rec = {"candidate": cid, "w_m": X.opening(0), "predicted_mm": min(v[0] for v in X.log[-1]["clearance_mm"].values()) if cid else X.tally["best_mm"], **({} if cid else {"refused": X.tally})}
    return cid, rec


def consider(a):
    """(what became of this seed, scene or None, record). Everything but the proof, which `select` asks for only if a scene is about to be kept."""
    import p2b_exclude as X
    kind, seed = a
    if not _p:
        _p.update({"sim": _Sim(), "hand": Boxes(), "real": Real()})
    s = draw(kind, seed)
    if s is None:
        return "no layout found", None, {}
    p, R = start_pose(s)
    r = _p["sim"].arm.ik([(p, R)], _p["sim"].arm.q_ref)
    if not r["converged"] or float(_p["sim"].arm.margins(r["q_end"]).min()) < 0.10:
        return "start posture near a joint limit", None, {}
    _p["real"].place(s)
    if kind != "alone" and _p["real"].clear(p, R, hm.FULL) < 0.020:
        return "start too close to an object", None, {}
    rec = {}
    if kind in ("holder", "blocks"):
        what, rec["open_hand"] = X.excluded(_p["real"], s, deployed_only=kind == "blocks", proof=False)
        if what != "obstructed":
            return what, None, rec
    if kind == "blocks":
        return "kept", s, rec
    looks = rec["looks"] = [look(s, k, C)[1] for k, C in ([(1, Strict), (1, Narrow)] if kind == "alone" else [(k, Narrow if kind == "holder" else Strict) for k in REPEATS])]
    if not all(x["candidate"] for x in looks):
        why = collections.Counter(max(("too close", "no path or opening", "joint margin"), key=lambda q: x["refused"][q]) for x in looks if not x["candidate"]).most_common(1)[0][0]
        return {"holder": "obstructed, but contract N refuses in some look", "roomy": "roomy, but contract H refuses in some look", "alone": "refused on the bare counter"}[kind] + f" ({why})", None, rec
    return "kept", s, rec


def select(first, quota=QUOTA, limit=MAX_DRAWS, pool=None, prove=None):
    """The scenes are the first that pass, whatever else could be said about them. `log`: every seed taken, in order."""
    from multiprocessing import Pool

    import p2b_exclude as X
    prove = prove or X.prove
    out = {"schema": "att4.p2b.selected.v3", "first_seeds": first, "quota": quota, "counts": {}, "log": {}, "scenes": []}
    for kind in KINDS:
        n, need, log, i = collections.Counter(), quota[kind], [], 0
        while need and i < limit:
            batch = []                                                  # seeds in order until enough scenes are in sight; only then the slow proofs, without the workers that search ahead
            with (pool or Pool)(20) as P:
                for what, s, rec in P.imap(consider, ((kind, first[kind] + k) for k in range(i, limit)), chunksize=1):
                    batch.append((what, s, rec))
                    if sum(b[1] is not None for b in batch) == need:
                        break
                P.terminate()
            for what, s, rec in batch:
                if s is not None and kind == "holder":
                    rec["open_hand"]["proof"] = {f"{1000 * w:.0f} mm": prove(s, w) for w in (X.NOMINAL_M, X.MEASURED_M)}
                    if not all(x["proved"] for x in rec["open_hand"]["proof"].values()):
                        what, s = "undecided: no overlap-free pose found, but none excluded by proof", None
                n["seeds taken"] += 1
                n[what] += 1
                log.append([first[kind] + i, what, {"open_hand_mm": (rec.get("open_hand") or {}).get("nominal_mm"), "refused_looks": [x["refused"] for x in rec.get("looks", []) if x.get("refused")]}])
                i += 1
                if s is not None:
                    need -= 1
                    out["scenes"].append({"kind": kind, "scene": s, "label": rec})
        out["counts"][kind], out["log"][kind] = {**n, "still_needed": need}, log
        print(kind, dict(out["counts"][kind]), flush=True)
    return out


def complete(d, first):
    """Reasons why a draw may not be used: every quota exactly met, no seed twice, every scene from its own stream, counts and log in agreement."""
    out, seeds = [], [(x["kind"], x["scene"]["seed"]) for x in d["scenes"]]
    for k in KINDS:
        mine = [s for q, s in seeds if q == k]
        if len(mine) != QUOTA[k] or d["counts"][k]["still_needed"]:
            out.append(f"{k}: {len(mine)} of {QUOTA[k]} scenes")
        if [row[0] for row in d["log"][k]] != list(range(first[k], first[k] + d["counts"][k]["seeds taken"])) or [row[0] for row in d["log"][k] if row[1] == "kept"] != mine:
            out.append(f"{k}: the log does not match the scenes")
    if len(set(s for _, s in seeds)) != len(seeds):
        out.append("a seed was used twice")
    if d["first_seeds"] != first or any(x["scene"] != json.loads(json.dumps(draw(x["kind"], x["scene"]["seed"]))) for x in d["scenes"]):
        out.append("a scene is not the one its seed gives")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    f = {"dev": HERE / "p2b_dev.json", "select": HERE / "p2b_selected.json"}.get(cmd)
    if cmd == "holder-model":
        (HERE / "holder/model.xml").write_text(model_xml())
    elif f is None or (cmd == "select" and f.exists()):
        sys.exit(__doc__ if f is None else "the evaluation scenes were already drawn")
    else:
        first = DEV if cmd == "dev" else EVAL
        d = json.loads(json.dumps(select(first), default=float))
        d["complete"] = complete(d, first)
        f.write_text(json.dumps(d, indent=1) + "\n")
        print(json.dumps(d["counts"], indent=1), d["complete"])
        for x in d["scenes"]:
            h = x["label"].get("open_hand", {})
            print(x["kind"], x["scene"]["seed"], x["scene"].get("pocket_m"), {k: h.get(k) for k in ("nominal_mm", "measured_mm", "proof")} if h else "", [(q["candidate"], q["predicted_mm"], q["w_m"]) for q in x["label"].get("looks", [])])
