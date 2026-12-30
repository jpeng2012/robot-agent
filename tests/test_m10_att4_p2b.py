"""ATT4-P2B CPU tests: scenes, the exclusion of the open hand, contract N, the bench and the verifier. No kitchen is built and no physics step is made.
The production path (launcher, worker, simulator class, executor, contracts, watch, recorder, verifier) runs on a kinematic stand-in: tests/p2b_standin.py.
"codex" in a name: a counterexample of the audits of 4b75828, fc1245a and 72bfa22 (docs/scale001/m10/audits/2026-12-22_ATT4_P2B_*_codex_*.md). "n1" to "n4": the implementer's own check of 5daf6fb.
"neon": a counterexample of Neon's confirmation of 1c5f939 (2026-12-23_ATT4_P2B_1c5f939_neon_confirmation.md)."""
import collections
import contextlib
import copy
import itertools
import json
import math
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ATT4 = ROOT / "docs/scale001/m10/ddce/att4"
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ATT4 / "p2b"), str(ATT4 / "p2"), str(ATT4 / "p1"), str(ATT4 / "hand_model")]
import p1_actions as AC  # noqa: E402
import p2_bench as B2  # noqa: E402
import p2b_bench as B  # noqa: E402
import p2b_evidence as EV  # noqa: E402
import p2b_exclude as X  # noqa: E402
import p2b_panel as P2  # noqa: E402
import p2b_scenes as S  # noqa: E402
import p2b_standin as Z  # noqa: E402
import p2b_verify as V  # noqa: E402

START = {"start": {"pos": [0.0, 0.0, 1.0], "yaw": 0.0, "tilt": [0.0, 0.0]}, "grasp": {}}
DEV = json.loads((ATT4 / "p2b/p2b_dev.json").read_text())
CODEX = {"kind": "holder", "seed": 681051, "pocket_m": 0.054126746858442466}      # the audit's scene: rejected now


@pytest.fixture(scope="module")
def kit():
    return S._Sim(), S.Boxes(), S.Real()


def holder(pocket=0.0535, kind="holder", at=(0.03, -0.05), dest=(0.03, 0.12), seed=1):
    return {"kind": kind, "seed": seed, "pocket_m": pocket, "pose": {S.TARGET: (*at, 0.0), S.HOLDER: (*at, 0.0)}, "dest": {"xy": list(dest), "yaw": 0.0, "radius_m": 0.02}, **START}


def blocks(faces=(0.052,) * 4, at=(0.03, -0.05), dest=(0.03, 0.17)):
    pose = {S.TARGET: (*at, 0.0)}
    for k, n in enumerate(S.BLOCKS):
        a = k * math.pi / 2
        pose[n] = (at[0] + (faces[k] + S.ST.HALF[n]) * math.cos(a), at[1] + (faces[k] + S.ST.HALF[n]) * math.sin(a), 0.0)
    return {"kind": "blocks", "seed": 1, "pose": pose, "face_mm": {}, "dest": {"xy": list(dest), "yaw": 0.0, "radius_m": 0.02}, **START}


# ================================================================== scenes
def test_a_scene_is_a_function_of_its_kind_and_seed_and_keeps_its_rules():
    for kind in S.KINDS:
        for seed in range(S.DEV[kind] + 500, S.DEV[kind] + 520):
            s = S.draw(kind, seed)
            assert json.dumps(s) == json.dumps(S.draw(kind, seed)) and set(s["pose"]) == set(S.OBJECTS[kind]) and s["layout_tries"] >= 1
            if S.HOLDER in s["pose"]:
                lo, hi = S.POCKET_M if kind == "holder" else S.ROOMY_M
                assert lo <= s["pocket_m"] <= hi and math.dist(s["pose"][S.HOLDER][:2], s["pose"][S.TARGET][:2]) <= S.OFF_CENTRE_M + 1e-9
                assert s["pose"][S.HOLDER][0] - S.outline(s["pocket_m"]) >= -0.09           # on the counter
    assert len({v for d in (S.DEV, S.EVAL) for v in d.values()}) == 8


def test_told_errors_are_recorded_ones_inside_the_calibration_and_the_sizes_stay_through_a_repeat():
    d = json.loads(S.ERRORS.read_text())
    assert d["bounds"] == {"xy_m": 0.005, "yaw_rad": 0.1, "size_m": 0.002}
    for s in (holder(), blocks()):
        for look in range(30):
            e, z = S.errors(s, 1, look)
            assert z == S.errors(s, 1, 0)[1] and set(e) == set(s["pose"])
            assert all(math.hypot(*e[o][:2]) <= 0.005 + 1e-9 and abs(e[o][2]) <= 0.10 + 1e-9 and max(map(abs, z[o])) <= 0.002 + 1e-9 for o in e)
        assert S.errors(s, 1, 0)[0] != S.errors(s, 1, 1)[0] and S.errors(s, 1, 0)[1] != S.errors(s, 2, 0)[1]
    assert {S.errors(holder(seed=k), 1, 0)[1][S.HOLDER][0] > 0 for k in range(30)} == {True, False}     # a pocket seen too large and too small


def test_the_grasps_and_the_placement_height_follow_the_told_sizes(kit):
    sim, _, _ = kit
    s = holder()
    t = S.Told(s, 1, lambda: s["pose"])
    m = S.model(sim, s, t)
    assert sim.geometry is t.geometry and t.geometry[S.TARGET]["rest_z"] == t.rest_z[0] == m.rest_z[0] and abs(m.rad[0] - t.geometry[S.TARGET]["half"][0] * math.sqrt(2)) < 1e-12
    assert m.cands[0][0]["height_m"] == pytest.approx(max(0.006, 0.022 - t.half_h[S.TARGET]))


def test_the_slim_cube_and_the_holder_are_what_the_geometry_says():
    import f040_robocasa_worker as V1C
    import mujoco
    import robocasa
    from robocasa.models.objects.objects import MJCFObject
    from robosuite.models.world import MujocoWorldBase
    o = MJCFObject("x", str(Path(robocasa.__path__[0]) / "models/assets/objects" / V1C.MODELS["cube_green"]), scale=tuple(1.25 * k for k in S.SCALE))      # 1.25: the registry's scale of this model
    size = np.asarray(o.size, float) / 2
    assert abs(max(size[:2]) - S.ST.HALF[S.TARGET]) < 2e-4 and abs(size[2] - S.ST.HALF_H[S.TARGET]) < 3e-4
    f = B.HERE / "holder/model.xml"
    assert f.read_text() == S.model_xml()
    for r in (S.POCKET_M[0], S.ROOMY_M[1]):
        h = MJCFObject("h", str(f), scale=(r / S.R0, r / S.R0, 1.0), density=B.HOLDER_DENSITY)
        assert np.allclose(np.asarray(h.size, float) / 2, [S.outline(r)] * 2 + [S.HOLDER_H / 2], atol=1e-5)
        w = MujocoWorldBase()
        w.merge_assets(h)
        w.worldbody.append(h.get_obj())
        m = w.get_model(mode="mujoco")
        assert B.HOLDER_MIN_KG < m.body_subtreemass[0] < 80
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        g = [i for i in range(m.ngeom) if m.geom_contype[i]]
        for i, x in zip(g, S.walls(r, S.HOLDER_H / 2, (0.0, 0.0, 0.0)), strict=True):
            assert np.allclose(m.geom_size[i], [x[2], x[1][1], x[3]], atol=1e-5) and np.allclose(d.geom_xpos[i][:2] - d.xpos[m.geom_bodyid[i]][:2], x[4:6], atol=1e-5)


# ================================================================== can a fully open hand stand at the cube?
def codex_scene():
    s = S.draw("holder", 681051)
    if abs(s["pocket_m"] - CODEX["pocket_m"]) > 1e-12:                   # the range of pockets was narrowed since: the audited scene as it was
        s = {**CODEX, **json.loads((ROOT / "tests/data_p2b_codex_681051.json").read_text())}
    return s


def test_codex_the_missed_grasp_is_found_and_the_scene_is_not_used(kit):
    """B3: 681051 was kept at a claimed -2.7 mm; the audit's pose overlaps by 1.92 mm only."""
    real, s = kit[2], codex_scene()
    F = X.Family(real, s, X.NOMINAL_M)
    witness = (-0.00416576, -0.00173008, 1.84782916, -0.1267753, 0.018, 0.0)
    assert -1.93 < 1000 * F.clear(witness) < -1.90 and all(lo - 1e-9 <= v <= hi + 1e-9 for v, (lo, hi) in zip(witness[:2] + witness[3:], F.bounds[:2] + F.bounds[3:]))
    best, pose, spread = X.best_open(real, s)
    assert best >= 1000 * F.clear(witness) - 1e-3 and spread < X.UNCERTAIN_MM
    what, rec = X.excluded(real, s, proof=False)
    assert what.startswith("undecided") and rec["nominal_mm"] == pytest.approx(best, abs=0.05) and rec["nominal_mm"] != round(rec["nominal_mm"], 1)


def test_both_hand_yaws_are_different_poses_and_both_are_searched(kit):
    F = X.Family(kit[2], codex_scene(), X.NOMINAL_M)
    a, b, yaw, tilt, dz, roll = -0.00416576, -0.00173008, 1.84782916, -0.1267753, 0.018, 0.0
    same, turned = F.clear([a, b, yaw, tilt, dz, roll]), F.clear([-a, -b, yaw + math.pi, -tilt, dz, roll])          # the same grip point and lean, the hand turned round: its rest direction is off by 7 degrees
    assert 1000 * same == pytest.approx(-1.916, abs=0.01) and 1000 * turned == pytest.approx(-2.808, abs=0.02) and F.bounds[2] == (0.0, 2 * math.pi)


def test_the_bound_is_never_below_a_pose_inside_its_box(kit):
    F = X.Family(kit[2], codex_scene(), X.NOMINAL_M)
    g, lo0, hi0 = np.random.default_rng(3), *(np.array([b[k] for b in F.bounds]) for k in (0, 1))
    for _ in range(400):
        size = (hi0 - lo0) * g.uniform(0, 0.12, 6)
        lo = lo0 + (hi0 - lo0 - size) * g.uniform(size=6)
        u = F.box_bound(lo, lo + size)
        inside = [v for v in (F.clear(lo + size * g.uniform(size=6)) for _ in range(5)) if v > -1.0]
        assert not inside or (max(inside) <= u + 1e-9 if u >= 0 else max(inside) < 0.0)


def test_the_proof_fails_where_a_hand_fits_and_holds_where_none_does(kit):
    wide = {**holder(0.066), "seed": 5}
    assert X.excluded(kit[2], wide)[0] == "an open hand fits" and not X._bound(kit[2], wide, X.NOMINAL_M, (0.0, 0.3), 200000)["proved"]
    assert X._bound(kit[2], S.draw("holder", 681005), X.NOMINAL_M, (0.0, 2 * math.pi / 60), 1000000)["proved"]      # one of the 60 parts of a kept scene's proof


def test_what_open_means():
    """40 mm is commanded; the least ever measured before closing is above MEASURED_M; at the sensor's 37 mm a hand fits only where its pads hardly touch the cube."""
    import v2_f028_skill as K
    import v2_f039_bench as Bn
    assert X.NOMINAL_M == K.FINGER_OPEN_M and X.SENSOR_M == K.FINGER_OPEN_M - K.FINGER_CLOSING_MARGIN_M and X.SENSOR_M < X.MEASURED_M < X.NOMINAL_M
    assert X.ROLL_RAD == K.CLOSE_ROT_TOL_RAD == 0.05 and K.CLOSE_POS_TOL_M == 0.004
    H = S.hm.Hand()
    pts = []
    for i, p, R in H.local(X.NOMINAL_M):
        if H.m.geom(i).name == "finger1_pad_collision":
            q = H.m.geom_size[i]
            pts = np.array([S.hm.Q.R_DOWN @ (R @ np.array([x, y, z]) + p) for x in (-q[0], q[0]) for y in (-q[1], q[1]) for z in (-q[2], q[2])])
    assert pts[:, 2].min() == pytest.approx(X.PAD_M[0], abs=2e-4) and pts[:, 2].max() == pytest.approx(X.PAD_M[1], abs=2e-4)
    assert X.purchase_mm(0.018) < 2.0 < 13.0 < X.purchase_mm(0.0065) and Bn.MIN_PAD_BELOW_TOP_M == 0.008          # the deployed rule keeps the grip point 8 mm below the top


def test_the_deployed_grasps_are_searched_with_their_execution_error(kit):
    b = blocks()
    what, rec = X.excluded(kit[2], b, deployed_only=True)
    assert what == "obstructed" and rec["nominal_mm"] < -2 and X.best_open(kit[2], b, seeds=(1, 2), pop=10, gens=50)[0] > 10          # blocked for the faces, free between the blocks


# ================================================================== contracts in the planner
def test_every_move_must_keep_ten_millimetres_and_each_refusal_says_why(kit):
    sim, hand, _ = kit
    for s, wide, plan in ((holder(), False, False), (holder(), True, False), (blocks(), False, False), (blocks((0.062,) * 4), False, False), (blocks((0.062,) * 4), True, True), (holder(0.079, "roomy", dest=(0.03, 0.14), at=(0.05, -0.08)), False, True)):
        m = S.model(sim, s, S.Told(s, 1, lambda: s["pose"]), wide)
        st = m.observe()
        with S.Strict(m, hand) as Q:
            cid = m.option(0, st, m.goal[0])
        assert (cid is not None) == plan, (s["kind"], wide, Q.tally)
        assert Q.tally["candidates"] == len(m.cands[0]) and (len(m.cands[0]) > 40) == wide
        if plan:
            x = Q.log[-1]["clearance_mm"]
            assert min(v[0] for v in x.values()) >= 10 and {"closing", "opening"} <= set(x)
        else:
            assert sum(Q.tally[k] for k in ("too close", "no path or opening", "joint margin")) == Q.tally["candidates"] and Q.tally["best_mm"] < 10 and Q.tally["limited_by"]
        assert "option" not in vars(m)


def test_the_check_covers_the_fingers_own_motions_and_the_way_up(kit):
    sim, hand, _ = kit
    s = holder()
    m = S.model(sim, s, S.Told(s, 1, lambda: s["pose"]))
    st, Q = m.observe(), S.Narrow(m, hand)
    c, sol = m.cands[0][0], Q.solids(0, st)
    low, x = Q.clear(0, st[0], m.goal[0], c, sol, start=S.start_pose(s))
    assert low >= 0.010 and {"narrowing", "closing", "opening", "way up", "entry", "approach", "lift", "transport", "lower", "retreat"} == set(x)
    nb = hand.neighbours(sol)
    over = np.array([s["pose"][S.HOLDER][0] + 0.055, s["pose"][S.HOLDER][1], 0.85]), S.hm.Q.R_DOWN                                 # low over a wall
    assert Q.way_up(over, 0.016, nb)[0] < 0.010 < Q.way_up((over[0] + [0, 0, 0.05], over[1]), 0.016, nb)[0]
    low = Q.clear(0, st[0], m.goal[0], c, sol, start=over)[0]                            # opening or closing the fingers there is part of the check
    assert low < 0.010
    whole = min(v[0] for v in S.M.clearance(hand, Q.own(0), st[0], m.goal[0], c, sol, w=Q.opening(0)).values())
    assert Q.clear(0, st[0], m.goal[0], c, sol)[0] <= whole + 1e-12                      # never looser than contract H's own path


def test_the_narrow_action_is_for_the_cube_only_at_a_width_the_gripper_can_be_told(kit):
    sim, hand, _ = kit
    s = blocks((0.064,) * 4)
    m = S.model(sim, s, S.Told(s, 1, lambda: s["pose"]))
    st = m.observe()
    with S.Narrow(m, hand) as Q:
        assert Q.opening(0) in S.GRID_M and Q.opening(0) >= Q._shape(0)[1] + AC.A["min_side_m"] - 1e-9 and all(Q.opening(i) is None for i in range(1, 5))
        assert m.option(0, st, m.goal[0]) is not None
        assert all(m.option(i, st, (st[i][0], st[i][1] + 0.1, st[i][2])) is None for i in range(1, 5))
        m.rad[0] = 0.034 * math.sqrt(2)
        assert Q.opening(0) is None                                      # nothing on the grid leaves 7 mm a side
    m.rad, m.margin = list(m.told.rad), lambda *a: 0.079
    with S.Narrow(m, hand) as Q:
        assert m.option(0, st, m.goal[0]) is None and Q.tally["joint margin"] > 0         # the deployed joint margin holds


@pytest.mark.parametrize("w", S.GRID_M)
def test_the_held_opening_needs_no_new_gripper_command(w):
    """The interface is not what is missing: the standard driver, told only close (+1), hold (0) and open (-1), reaches and holds exactly the same targets."""
    lim, speed = AC.Limiter(w), 0.2
    a, b = np.array([1.0, -1.0]), np.array([1.0, -1.0])
    for want in [-1.0] * 12 + [1.0] * 14 + [-1.0] * 14:                   # hold narrow, close, open to narrow again
        a = lim.drive(a, [want])
        cmd = 1.0 if want > 0 else float(np.sign(round(b[0] - lim.goal, 6)))
        b = np.clip(b + np.array([-1.0, 1.0]) * speed * np.sign(cmd), -1.0, 1.0)          # robosuite PandaGripper.format_action
        assert np.allclose(a, b, atol=1e-9)
    assert abs(0.02 * (1 + b[0]) - w) < 1e-9


# ================================================================== the kitchen's object list
def test_all_objects_are_created_and_only_ours_are_scaled(monkeypatch):
    """The scene class of f040 lists four objects at most, and RoboCasa takes object files from its own registry only."""
    import f040_robocasa_worker as V1C
    B.register(0.060)
    B.register(0.060)                                                    # twice is once
    monkeypatch.setattr(V1C, "ASSET_ROOT", "/assets")
    import v2_f046_worker as M46
    me = types.SimpleNamespace(counter=None)
    for kind, scales in (("blocks", [list(S.SCALE)] + [None] * 4), ("holder", [list(S.SCALE), [0.060 / S.R0] * 2 + [1.0]]), ("alone", [list(S.SCALE)])):
        keys = [M46.Wk.ASSETS[o] for o in S.OBJECTS[kind]]
        monkeypatch.setattr(V1C, "ACTIVE", keys)
        c = V1C._make_scene_class()
        out = c._get_obj_cfgs(me)
        assert c.__name__ == "F038Counter" and [x["name"] for x in out] == keys == list(dict.fromkeys(keys)) and [x.get("object_scale") for x in out] == scales
    own = str(B.HERE / "holder/model.xml")
    kw, info = c.sample_object(me, own, graspable=True, object_scale=[1.1, 1.1, 1.0])
    assert kw == {"mjcf_path": own, "scale": (1.1, 1.1, 1.0), "density": B.HOLDER_DENSITY} and {"mjcf_path", "groups_containing_sampled_obj", "cat"} <= set(info)
    monkeypatch.setattr(c.__mro__[1], "sample_object", lambda self, groups, *a, **k: ("theirs", groups, k["object_scale"]), raising=False)
    assert c.sample_object(me, "/assets/x.xml", object_scale=None) == ("theirs", "/assets/x.xml", None)


# ================================================================== the production path on the stand-in
def scenes(kind):
    return [x for x in DEV["scenes"] if x["kind"] == kind]


READ_TEXT = Path.read_text                                               # the original: the module-wide run below keeps its own redirection open


def no_process(*a, **k):
    raise AssertionError("a test must never start a real worker")


class NoWorker(B.subprocess.Popen):
    def __init__(self, args, *a, **k):
        assert "worker" not in args, "a test must never start a real worker"
        super().__init__(args, *a, **k)


@pytest.fixture
def bench(monkeypatch, tmp_path):
    """The real bench on stand-in kitchens and the development scenes, with its own output folder and authorization."""
    monkeypatch.setattr(B, "OUT", tmp_path / "out")
    monkeypatch.setattr(B, "GO", tmp_path / "GO.json")
    monkeypatch.setattr(B, "selected", lambda: DEV["scenes"])
    monkeypatch.setattr(B, "impl_hashes", lambda: {"code": "as authorized"})
    monkeypatch.setattr(B, "preflight", lambda: {"ok": True})
    monkeypatch.setattr(B.BN, "sampling", lambda job: contextlib.nullcontext())
    monkeypatch.setattr(S, "EVAL", S.DEV)
    monkeypatch.setattr(V, "HERE", tmp_path)
    monkeypatch.setattr(B, "HERE", B.HERE)
    (tmp_path / "p2b_selected.json").write_text(json.dumps(DEV))
    monkeypatch.setattr(B.subprocess, "Popen", NoWorker)
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: READ_TEXT(tmp_path / "p2b_selected.json" if self.name == "p2b_selected.json" else self, *a, **k))
    for f in ("PROTOCOL", "CONTRACT_N"):
        assert getattr(B, f).exists()
    B.GO.write_text(json.dumps(B.go_template()))
    Z.FAULTS.clear()
    with Z.standin(monkeypatch):
        yield B
    Z.FAULTS.clear()


def inline(job, log):
    """The launcher's worker, in this process."""
    try:
        with contextlib.redirect_stdout(log):
            B.worker(job)
        rc = 0
    except SystemExit as x:
        rc = x.code
    except Exception:                                                    # a worker that crashes
        rc = 1
    return types.SimpleNamespace(wait=lambda timeout=None: rc)


@pytest.fixture(scope="module")
def whole(tmp_path_factory):
    """One complete run of the real launcher, workers and recorder; its records are copied and damaged by the tests below."""
    from _pytest.monkeypatch import MonkeyPatch
    mp, d = MonkeyPatch(), tmp_path_factory.mktemp("whole")
    g = bench.__wrapped__(mp, d) if hasattr(bench, "__wrapped__") else bench.__pytest_wrapped__.obj(mp, d)
    next(g)
    try:
        run = B.launch(spawn=inline, host=lambda: [])
        yield types.SimpleNamespace(dir=d, run=run)
    finally:
        with contextlib.suppress(StopIteration):
            next(g)
        mp.undo()


@pytest.fixture
def damaged(whole, bench, tmp_path):
    shutil.copytree(whole.dir / "out", B.OUT)
    shutil.copy(whole.dir / "GO.json", B.GO)
    out = B.OUT
    yield out
    shutil.rmtree(out)                                                   # 16 MB each, some 200 of them


def edit(f, change):
    rows = [json.loads(x) for x in Path(f).read_text().splitlines()]
    Path(f).write_text("".join(json.dumps(r) + "\n" for r in change(rows)))


def fake_exclusion(monkeypatch, what="obstructed"):
    monkeypatch.setattr(X, "excluded", lambda real, s, **k: (what, {"nominal_mm": -2.5}))
    monkeypatch.setattr(P2, "second_proof", lambda s, w, reserve: {"proved": reserve < 0.001})


def test_the_whole_production_path_runs_and_is_judged_from_its_records(whole, damaged, monkeypatch):
    """B1 and B2: launcher, nine workers, 48 isolated trials, handoff, gate, recorder and verifier together."""
    assert whole.run["end"] == "complete" and [p["rc"] for p in whole.run["processes"]] == [0] * 9
    rows = B.rows_of(0)
    assert [(r["arm"], r["repeat"], r["seed"]) for r in rows[:-1]] == [(e["arm"], e["repeat"], e["seed"]) for e in B.expected() if e["job"] == 0] and len({r["path"] for r in rows[:-1]}) == 48 and {r["repeat"] for r in rows[:-1]} == set(range(1, 9))
    fake_exclusion(monkeypatch)
    out = V.main()
    assert out["problems"] == [] and out["overall"]["answer"] == "POSITIVE" and out["overall"]["level_2"] == 4
    c = out["isolated_cube"]["completed_of_8"]
    assert all(v[1] == 8 for v in c.values()) and c["learned:full:true"][0] == c["learned:narrow:as open"][0] == 8 and c["learned:narrow:true"][0] == 0        # the stand-in's "skill" is confused by a narrow reading: a paired condition
    for x in out["scenes"]:
        assert x["classification"]["reading"] == {"holder": V.L2, "blocks": V.L1, "roomy": V.NOTHING}[x["kind"]]
        for arm, ts in x["trials"].items():
            assert all(t["status"] == ("refused" if arm == "wide" else "done") for t in ts), (x["key"], arm, ts)
    t = next(x for x in out["scenes"] if x["kind"] == "holder")["trials"]["narrow"][0]["verified"]
    assert t["moves"][0]["whole"] and t["moves"][0]["lifted_mm"] > 10 and t["setup_steps"] == 5 and not t["robot_touched_others"]


def test_a_cube_held_otherwise_is_never_carried(damaged):
    """The learned skill, shown a narrow reading, closes too early: the release request is then not the checked one. A failed trial on the bare counter, before any transport."""
    got, n = V.paths(damaged, 0)[0], 0
    for r in B.rows_of(0)[:-1]:
        if r["moves"][0]["stop"] == B.HELD_OTHERWISE:
            n += 1
            assert r["arm"] in ("cell:learned:narrow:true", "cell:learned:full:as narrow") and not r["outcome"]["goal"] and not (got[r["path"]][0]["skill"] == "place").any()
    assert n and "contract" in B.HELD_OTHERWISE


def test_every_request_that_ran_is_the_one_that_was_checked(damaged):
    n = 0
    for j in B.jobs():
        for r in B.rows_of(j["job"]):
            for m in r.get("moves") or []:
                if m["steps"] and m["stop"] != B.HELD_OTHERWISE:
                    n += 1
                    q = {x["request"]: x for x in m["requests"]}
                    assert q["grasp"]["differs_by_m"] == 0 and ("release" not in q or q["release"]["differs_by_m"] < 0.002)
    assert n > 60


DAMAGE = {
    "the run was stopped (codex)": lambda o: (o / "RUN.json").write_text(json.dumps({**json.loads((o / "RUN.json").read_text()), "end": "stopped at job 8: SAFETY"})),
    "the run never ended": lambda o: (o / "RUN.json").write_text(json.dumps({**json.loads((o / "RUN.json").read_text()), "end": "incomplete", "finished": None})),
    "a worker failed": lambda o: (o / "RUN.json").write_text((o / "RUN.json").read_text().replace('"rc": 0', '"rc": 1', 1)),
    "job 0 is missing (codex)": lambda o: (o / "w00.jsonl").unlink(),
    "the last control is missing (codex)": lambda o: (o / "w08.jsonl").unlink(),
    "a worker's end is missing": lambda o: edit(o / "w02.jsonl", lambda r: r[:-1]),
    "a trial is missing": lambda o: edit(o / "w01.jsonl", lambda r: r[:5] + r[6:]),
    "a trial is there twice (codex)": lambda o: edit(o / "w01.jsonl", lambda r: r[:5] + [r[4]] + r[6:]),
    "three times repeat 1 (codex)": lambda o: edit(o / "w01.jsonl", lambda r: [{**x, "repeat": 1} if x.get("arm") == "narrow" else x for x in r]),
    "another seed": lambda o: edit(o / "w01.jsonl", lambda r: [{**r[0], "seed": 1}] + r[1:]),
    "another start state": lambda o: edit(o / "w01.jsonl", lambda r: r[:2] + [{**r[2], "reset_hash": "other"}] + r[3:]),
    "another controller state": lambda o: edit(o / "w01.jsonl", lambda r: r[:2] + [{**r[2], "start_state": {"gripper": [0, 0]}}] + r[3:]),
    "steps made but not recorded": lambda o: edit(o / "w01.jsonl", lambda r: [{**x, "recorded_steps": x["recorded_steps"] + 1} if x.get("arm") == "narrow" else x for x in r]),
    "a recorder file is lost": lambda o: (o / "paths/w01_00003.npz").unlink(),
    "a recorder index line is lost": lambda o: edit(o / "paths/w01_index.jsonl", lambda r: r[:3] + r[4:]),
    "recorder errors": lambda o: edit(o / "paths/w01_index.jsonl", lambda r: r[:-1] + [{**r[-1], "errors": 2}]),
    "a path recorded twice": lambda o: edit(o / "paths/w01_index.jsonl", lambda r: r[:-1] + [r[0], {**r[-1], "steps": r[-1]["steps"] + r[0]["steps"]}]),
    "a watch report is missing": lambda o: (o / "safety_w03.json").unlink(),
    "a violation nobody stopped for": lambda o: (o / "safety_w03.json").write_text(json.dumps([{**json.loads((o / "safety_w03.json").read_text())[0], "violations": [{"why": "joint margin"}]}])),
    "steps not watched": lambda o: (o / "safety_w03.json").write_text(json.dumps([{**json.loads((o / "safety_w03.json").read_text())[0], "steps": 1, "checked": 1}])),
    "the gate says more than job 0": lambda o: (o / "gate.json").write_text(json.dumps({"completed": {}, "allowed": {"learned:narrow:as open": True}})),
    "another skill was served": lambda o: edit(o / "policy_checkpoints.jsonl", lambda r: [{**r[0], "ok": False}] + r[1:]),
    "the code changed since": lambda o: B.GO.write_text(json.dumps({**json.loads(B.GO.read_text()), "sha256": {"code": "other"}})),
    "over the step limit (codex)": lambda o: edit(o / "w05.jsonl", lambda r: [{**x, "steps": 810} if x.get("arm") == "clear" else x for x in r]),
    "a scene was dropped from the middle": lambda o: edit(o / "w01.jsonl", lambda r: r[:-1] + [{"record": "dropped", "job": 1}, r[-1]]),
}


@pytest.mark.parametrize("name", DAMAGE)
def test_no_damaged_record_ever_gives_an_answer(name, damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    assert V.run_problems() == []
    DAMAGE[name](damaged)
    try:
        out = V.main()
    except (OSError, ValueError, KeyError):                              # unreadable is not an answer either
        return
    assert out["problems"] and out["overall"]["answer"] in ("INFRASTRUCTURE", "UNSAFE") and not out["scenes"], name


def alter(o, tag, label, change):
    """Rewrite the recorded columns of one path."""
    for line in (o / f"paths/{tag}_index.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("label") == label:
            z = dict(np.load(o / "paths" / r["file"]))
            change(z)
            np.savez_compressed(o / "paths" / r["file"], **z)


def geom(o, z_tag, name):
    f = next(o.glob(f"paths/model_{z_tag}.json"))
    return json.loads(f.read_text())["geom_names"].index(name)


def task(z):
    return z["phase"] != "reset"


def touch(z, a, b, k=30):
    """One more contact, at step k, in all contact columns."""
    q = np.asarray(z["c_row"]).astype(int)
    at = int(np.searchsorted(q, k, "right"))
    for c in EV.CONTACTS:
        z[c] = np.insert(z[c], at, {"c_row": k, "c_geom": [a, b]}.get(c, 0.0), axis=0)


def no_contacts(z):
    for c in EV.CONTACTS:
        z[c] = z[c][:0]


# name: (change of the second narrow trial of one scene, what becomes of the trial; None: of the whole run)
CHANGES = {
    "never closed on the cube": (lambda z, g: no_contacts(z), "unproven"),
    "never lifted": (lambda z, g: z["object_pos"].__setitem__((slice(None), 0, 2), z["object_pos"][0, 0, 2]), "unproven"),
    "opened wider than checked": (lambda z, g: z["qpos_finger"].__setitem__(slice(20, 30), [0.025, -0.025]), "unproven"),
    "it slipped in the hand": (lambda z, g: z["object_pos"].__setitem__((slice(len(z["phase"]) // 2, len(z["phase"]) // 2 + 5), 0, 1), z["object_pos"][len(z["phase"]) // 2, 0, 1] + 0.02), "unproven"),
    "never let go": (lambda z, g: z["qpos_finger"].__setitem__(slice(first_close(z) + 10, None), [0.008, -0.008]), "unproven"),
    "it ended off the goal": (lambda z, g: z["object_pos"].__setitem__((slice(-40, None), 0, 0), z["object_pos"][-40:, 0, 0] + 0.05), "contradictory"),
    "the opening was not held": (lambda z, g: z.update(w_limit_m=np.full(len(z["w_limit_m"]), np.nan)), "INFRASTRUCTURE"),
    "it began somewhere else": (lambda z, g: z["object_pos"].__setitem__((slice(None, 40), 0, 0), z["object_pos"][:40, 0, 0] + 0.01), "INFRASTRUCTURE"),
    "it touched the holder": (lambda z, g: touch(z, g["finger"], g["wall"]), "UNSAFE"),
    "the cube touched the holder": (lambda z, g: touch(z, g["cube"], g["wall"]), "UNSAFE"),
    "the holder moved": (lambda z, g: z["object_pos"].__setitem__((slice(50, None), 1, 0), z["object_pos"][50:, 1, 0] + 0.006), "UNSAFE"),
    "a late stop": (lambda z, g: mark(z, "contract: 3.0 mm to holder (finger)"), "UNSAFE"),
    "near a joint limit": (lambda z, g: z["qpos_arm"].__setitem__((60, 3), -3.05), "UNSAFE"),
}


@pytest.mark.parametrize("name", CHANGES)
def test_the_judge_needs_every_stage_and_never_trusts_the_flags(name, damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    f, want = CHANGES[name]
    key = B.jobs()[1]["key"]
    idx = next(json.loads(x) for x in (damaged / "paths/w01_index.jsonl").read_text().splitlines() if json.loads(x).get("label") == f"{key}|narrow|2")
    st = json.loads((damaged / f"paths/model_{idx['model']}.json").read_text())
    own = {k: next(x["id"] for x in st["geoms"] if x["owner"] == o) for k, o in (("cube", S.TARGET), ("wall", S.HOLDER))}
    own["finger"] = next(k for k, n in enumerate(st["geom_names"]) if n.startswith("gripper0") and "finger1_pad" in n)
    alter(damaged, "w01", f"{key}|narrow|2", lambda z: f(z, own))
    reindexed(damaged)
    out = V.main()
    if want.isupper():
        assert out["overall"]["answer"] == want and out["scenes"] == []
        return
    t = out["scenes"][0]["trials"]["narrow"][1]
    assert t["status"] == want, (name, t["status"], t.get("why"))
    assert out["scenes"][0]["classification"]["reading"] == V.OPEN and out["overall"]["answer"] == "POSITIVE" and out["overall"]["level_2"] == 3          # three others remain


def test_codex_one_frame_at_the_goal_is_no_move(damaged, monkeypatch):
    """B2: a path with a single frame at the goal, no neighbours and no evidence of a grasp earned Level 2."""
    key = B.jobs()[1]["key"]
    got, _ = V.paths(damaged, 1)
    z, st = got[f"{key}|narrow|1"]
    one = {k: (v[-1:] if not k.startswith("c_") else v[:0]) for k, v in z.items()}
    s = B.jobs()[1]["scenes"][0]["scene"]
    v = V.judge(one, st, s, S.TARGET, {o: S.HOLDER_H / 2 if o == S.HOLDER else S.ST.HALF_H[o] for o in st["objects"]}, 0.016)
    assert v["at_goal"] and not v["at_rest"] and not v["shown"] and not v["done"]


def test_a_request_with_too_little_room_or_another_opening_is_found(damaged, monkeypatch):
    r, got = next(r for r in B.rows_of(1) if r.get("arm") == "narrow"), V.paths(B.OUT, 1)[0]
    s = V.scene_for(1, r["seed"])
    look = lambda r: EV.examine(r, *got[r["path"]], s)                                                          # noqa: E731
    assert look(r) == {"hard": [], "bare": [], "problems": [], "doubts": []}
    for w in (0.018, 0.012, 0.020):
        q = copy.deepcopy(r)
        q["moves"][0]["request"]["width_m"] = w
        assert any("not the registered ones" in p for p in look(q)["problems"])
    monkeypatch.setitem(B2.H, "clear_m", 0.030)                            # the same request under a stricter rule: the check really is computed again
    assert any("of clearance was carried out" in x for x in look(r)["hard"])


# ================================================================== safety and limits while running
def run_job(kind, faults=None, allowed=None, raw=None, arms=None, monkeypatch=None, n=1):
    """One job through `play` on the stand-in, with the real recorder, set-up and watch."""
    import p1a_pilot  # noqa: F401
    import p2_safe as SF
    import v2_f049_worker as H
    B.OUT.mkdir(parents=True, exist_ok=True)
    j = next(q for q in B.jobs() if q["kind"] == kind)
    if arms:
        real = B.expected
        monkeypatch.setattr(B, "expected", lambda: [e for e in real() if arms(e)])
    rows, report = [], []
    with B.recording("w77") as rec, SF.forward(report) as watch:
        B.register(j["scenes"][0]["scene"].get("pocket_m"))
        Sim = B.sim_class()
        sims = {True: Sim([S.TARGET]), **({} if kind == "alone" else {False: Sim(list(S.OBJECTS[kind]))})}
        ctls = {True: (*H._controllers("w77", True)[:3],), False: (*H._controllers("w77", False)[:3],)}
        Z.FAULTS.update(faults or {})
        end = B.play(j, sims, ctls, S.Boxes(), raw or H.move, rec, rows.append, allowed, watch)
    return end, rows, report, sims


ALL = {":".join(c): True for c in B.CELLS}


def test_a_neighbour_that_moves_ends_the_run_at_once(bench, monkeypatch):
    end, rows, _, _ = run_job("holder", {"push": B.HOLD, "after": 3.0}, arms=lambda e: e["arm"] == "narrow", monkeypatch=monkeypatch)
    assert end.startswith("safety") and "displaced" in end and len(rows) == 1


@pytest.mark.parametrize("why,ends", [("contract: hand sensors not finite or out of range", True), ("contract: 3.0 mm to holder (finger)", True), ("robot contact with the kitchen", True), ("joint margin (joint 7)", True), ("contract: stopped for another reason", True),
                                      *((w, False) for w in B.ALONE_OUTCOMES)])
def test_codex_only_the_listed_outcomes_are_waived_on_the_bare_counter(why, ends, bench, monkeypatch):
    """B4: every stop beginning with "contract" was waived."""
    def raw(sim, m, i, est, tgt, cid, *a, **kw):
        sim.step(AC.hold_action())
        return {**B2.not_moved(m, i, cid, None), "steps": 1, "stop": why}
    end, rows, _, _ = run_job("alone", raw=raw, arms=lambda e: e["arm"] == "cell:learned:full:true" and e["repeat"] < 3, monkeypatch=monkeypatch)
    assert (end or "").startswith("safety") == ends and len(rows) == (1 if ends else 2)
    assert (V.unsafe({"stops": [why], "robot_touched_others": {}, "objects_touched_each_other": {}, "others_disturbed": [], "joint_margin_rad": 1.0}, True, B.ALONE_OUTCOMES) is None) != ends
    assert V.unsafe({"stops": [why], "robot_touched_others": {}, "objects_touched_each_other": {}, "others_disturbed": [], "joint_margin_rad": 1.0}, False, B.ALONE_OUTCOMES)            # near other objects nothing is waived


def test_codex_the_gate_needs_eight_different_cubes_judged_from_their_paths(damaged, monkeypatch):
    """B4: six copies of one row without a single move opened the gate."""
    assert V.gate()["allowed"]["learned:narrow:as open"] and not V.gate()["allowed"]["learned:narrow:true"]
    monkeypatch.setattr(V, "cells", lambda: {"learned:full:true": [(1, "done")] * 8, "learned:narrow:as open": [(k, "done" if k < 7 else "failed") for k in range(1, 9)], "learned:narrow:true": [(k, "unproven") for k in range(1, 9)]})
    assert V.gate()["allowed"] == {"learned:full:true": False, "learned:narrow:as open": True, "learned:narrow:true": False}
    monkeypatch.undo()


def test_the_learned_skill_needs_the_matching_condition_and_the_cube_alone(bench, monkeypatch):
    only = lambda e: "learned" in e["arm"]                                                                      # noqa: E731
    end, rows, _, _ = run_job("holder", allowed={**ALL, "learned:narrow:as open": False}, arms=only, monkeypatch=monkeypatch)
    assert end is None and all(r["skipped"].startswith("gated") for r in rows) and len(rows) == 4


def test_a_scene_control_that_fails_keeps_the_learned_skill_away(bench, monkeypatch):
    import v2_f049_worker as H

    def raw(sim, m, *a, **kw):
        mv = H.move(sim, m, *a, **kw)
        if len(sim.names) == 1:
            sim._set_object(S.TARGET, (0.0, -0.17), 0.0, lift=0.0)
            sim.env.sim.forward()
        return mv
    end, rows, _, _ = run_job("holder", allowed=ALL, raw=raw, arms=lambda e: "learned" in e["arm"], monkeypatch=monkeypatch)
    assert [r.get("skipped", "")[:7] for r in rows] == ["", "control", "control", "control"]


def test_codex_all_moves_together_have_a_limit(bench, monkeypatch):
    """M6: five moves of 130 steps, or three of 270, were possible."""
    import v2_f048_worker as G
    for each, moves, steps in ((130, 4, 520), (270, 3, 750)):
        with monkeypatch.context() as mp:
            mp.setattr(G, "make_plan", lambda m, how, st, max_moves: {"action": "SELECT", "steps": [{"object": 1, "target": (*m.buffers[0], 0.0), "candidate": "x"}], "nodes": 1, "planning_s": 0.0})
            mp.setattr(S.Strict, "option", lambda self, i, st, tgt, checked=True: self.ok.__setitem__(self.key(i, st[i], tgt, "x"), (self.m.cands[1][0], [])) or "x")
            mp.setattr(B2, "move_H", lambda sim, Q, raw, m, i, *a, **k: [sim.step(AC.hold_action()) for _ in range(each)] and {**B2.not_moved(m, i, "x", {"refused": None}), "steps": 1})
            mp.setattr(S.UModel if hasattr(S, "UModel") else G.UModel, "observe", lambda self: tuple((0.0, 0.0, 0.0, 0) if k == 0 else (*self.buffers[0], 0.0, 0) for k in range(self.n)))
            end, rows, _, _ = run_job("blocks", arms=lambda e: e["arm"] == "clear" and e["repeat"] == 1, monkeypatch=mp)
            assert (len(rows[0]["moves"]), rows[0]["steps"]) == (moves, steps) and rows[0]["end"] in ("no move or time left", "step limit reached"), rows[0]["end"]


def test_the_step_limit_stops_a_motion_in_the_middle_and_nothing_more_is_commanded(bench, monkeypatch):
    monkeypatch.setattr(B, "HORIZON", 60)
    end, rows, report, _ = run_job("holder", arms=lambda e: e["arm"] == "narrow" and e["repeat"] == 1, monkeypatch=monkeypatch)
    assert end is None and rows[0]["steps"] == 60 and rows[0]["end"] == "step limit reached" and report[0]["steps"] == 65 and not rows[0]["outcome"]["goal"]


def test_codex_the_reset_does_not_depend_on_what_was_moved_last(bench, monkeypatch):
    """M5: after a failed block move the block, not the cube, was put at the cube's place."""
    j = next(q for q in B.jobs() if q["kind"] == "blocks")
    s = j["scenes"][0]["scene"]
    import p2_safe as SF
    with SF.start_state([]):
        B.register()
        sim = B.sim_class()(list(S.OBJECTS["blocks"]))
        a = sim.reset_task(B.scene_of(s))["state_hash"], B.start_digest(sim)
        for o in S.BLOCKS:
            sim.set_geometry(S.Told(s, 1, lambda: s["pose"]).geometry)
            sim.activate(o)
            assert (sim.reset_task(B.scene_of(s))["state_hash"], B.start_digest(sim)) == a and sim.obj == S.TARGET and sim.geometry is None and B.same_scene(sim, s, S.OBJECTS["blocks"]) == []


def test_codex_the_placement_uses_the_told_height_and_the_score_the_true_one(bench):
    """M5: the request was built with the simulator's resting height."""
    import p2_safe as SF
    s = scenes("holder")[0]["scene"]
    told = S.Told(s, 2, lambda: s["pose"])
    with SF.start_state([]):
        B.register(s["pocket_m"])
        sim = B.sim_class()(list(S.OBJECTS["holder"]))
        sim.reset_task(B.scene_of(s))
        true = sim.rest_z
        sim.set_geometry(told.geometry)
        sim.set_destination(s["dest"], 0.0)
        sim.begin_place()
        p, _ = sim.eef()
        assert abs((sim.goal_world_b[0][2] - told.rest_z[0]) - (p[2] - sim.cube()[0][2])) < 1e-9 and sim.rest_z == true != told.rest_z[0]


def test_a_request_that_is_not_the_checked_one_ends_the_run(bench, monkeypatch):
    import v2_f049_worker as H

    def raw(sim, m, i, est, tgt, cid, *a, **kw):
        return H.move(sim, m, i, (est[0] + 0.002, *est[1:]), tgt, cid, *a, **kw)
    end, rows, _, _ = run_job("holder", raw=raw, arms=lambda e: e["arm"] == "narrow", monkeypatch=monkeypatch)
    assert end.startswith("safety: contract: the grasp request differs") and rows[0]["steps"] < 20                         # only the fingers had moved


def test_after_a_failed_grasp_the_way_out_is_checked_from_where_the_hand_is(bench, monkeypatch):
    s = scenes("holder")[0]["scene"]
    seen = []

    def raw(sim, m, i, est, tgt, cid, *a, **kw):
        n, x = 0, s["pose"][S.HOLDER]
        while n < 90 and sim.eef()[0][2] > 0.836:                         # goes down over a wall instead of into the pocket
            e = np.array([x[0] + 0.062, x[1], 0.831]) - sim.eef()[0]
            sim.step(S.K.track_action(e, np.zeros(3), -1.0))
            n += 1
        seen.append(sim.used)
        return {**B2.not_moved(m, i, cid, None), "steps": n}
    monkeypatch.setitem(B2.H, "stop_m", -1.0)                             # (only here: the live guard would end it earlier)
    end, rows, _, _ = run_job("holder", raw=raw, arms=lambda e: e["arm"] == "narrow" and e["repeat"] == 1, monkeypatch=monkeypatch)
    ap = rows[0]["moves"][0]["aperture"]
    assert end is None and ap["stayed"] and ap["way_up"][0] < 10 and rows[0]["steps"] == seen[0] and not rows[0]["moves"][0]["complete"]


def test_opening_and_reading_are_paired_conditions(bench, monkeypatch):
    seen = {}
    for c in B.CELLS:
        def raw(sim, m, i, est, tgt, cid, *a, c=c, **kw):
            seen[c] = round(1000 * AC.fingers(sim)[0]), round(1000 * abs(sim.observe()["finger_qpos"][0])), round(1000 * abs(float(sim.observe()["state"][AC.STATE_FINGERS][0])))
            return B2.not_moved(m, i, cid, None)
        with monkeypatch.context() as mp:
            run_job("alone", raw=raw, arms=lambda e: e["arm"] == ":".join(("cell", *c)) and e["repeat"] == 1, monkeypatch=mp)
    assert seen == {("scripted", "full", "true"): (40, 40, 40), ("scripted", "narrow", "shifted"): (16, 40, 40), ("learned", "full", "true"): (40, 40, 40), ("learned", "narrow", "as open"): (16, 40, 40),
                    ("learned", "narrow", "true"): (16, 16, 16), ("learned", "full", "as narrow"): (40, 16, 16)}


def test_the_truth_decides_nothing_in_a_trial(bench, monkeypatch):
    """M5: whether a block counted as stuck came from the executor's `complete`, which the harness scores on the truth."""
    import v2_f049_worker as H
    runs = []
    for flag in (True, False):
        def raw(*a, flag=flag, **kw):
            return {**H.move(*a, **kw), "complete": flag, "xy_err_m": 9.0}
        with monkeypatch.context() as mp:
            _, rows, _, _ = run_job("blocks", raw=raw, arms=lambda e: e["arm"] == "clear" and e["repeat"] == 1, monkeypatch=mp)
        runs.append([(m["object"], m["candidate"], m["steps"]) for m in rows[0]["moves"]] + [rows[0]["end"]])
    assert runs[0] == runs[1] and runs[0][-1] == "made" and len(runs[0]) > 2


# ================================================================== authorization and launch
def test_nothing_runs_without_its_own_go(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "GO", tmp_path / "go.json")
    monkeypatch.setattr(B, "OUT", tmp_path / "out")
    assert not B.go_check()["ok"]
    for f in (B.launch, lambda: B.worker(0)):
        with pytest.raises(SystemExit):
            f()
    monkeypatch.setattr(B, "impl_hashes", lambda: {"x": "1"})
    for f in ("PROTOCOL", "CONTRACT_N", "CONTRACT_H", "CONTRACT_A"):
        monkeypatch.setattr(B, f, tmp_path / f)
        (tmp_path / f).write_text(f)
    B.GO.write_text(json.dumps(B.go_template()))
    assert B.go_check()["ok"]
    for k, v in (("experiment", "ATT4-P2A"), ("contracts_approved", ["H", "A"]), ("hard_cap_gpu_worker_hours", 2), ("workers", 2), ("api_usd", 1), ("sha256", {})):
        B.GO.write_text(json.dumps({**B.go_template(), k: v}))
        assert not B.go_check()["ok"], k
    B.GO.write_text((ATT4 / "p2/GO_att4_p2a.json").read_text())
    assert not B.go_check()["ok"]


def test_a_worker_runs_only_when_the_launcher_has_started_its_job(bench):
    B.OUT.mkdir()
    for run, ok in (({"current": 2}, False), ({"current": 1, "finished": "x"}, False), ({"current": 1}, True)):
        (B.OUT / "RUN.json").write_text(json.dumps({"go_sha256": B.sha(B.GO), **run}))
        assert B.go_check(worker=(1,))["ok"] == ok
    (B.OUT / "w01.jsonl").write_text("")
    assert not B.go_check(worker=(1,))["ok"]                             # never twice


@pytest.mark.parametrize("rc,want", [(3, "SAFETY"), (4, "INFRASTRUCTURE"), (1, "ended with 1"), (0, "did not end by itself")])
def test_the_launcher_stops_at_the_first_fault_and_runs_once(rc, want, bench):
    n = []
    run = B.launch(spawn=lambda job, log: n.append(job) or types.SimpleNamespace(wait=lambda timeout=None: rc), host=lambda: [])
    assert want in run["end"] and n == [0] and V.overall([], V.run_problems())["answer"] == ("UNSAFE" if rc == 3 else "INFRASTRUCTURE")
    with pytest.raises(SystemExit):
        B.launch(spawn=no_process, host=lambda: [])


def test_codex_a_launcher_that_breaks_does_not_call_the_run_complete(bench):
    def broken(job, log):
        raise RuntimeError("x")
    with pytest.raises(RuntimeError):
        B.launch(spawn=broken, host=lambda: [])
    assert json.loads((B.OUT / "RUN.json").read_text())["end"].startswith("incomplete")


def test_a_draw_that_is_not_complete_is_not_run(bench):
    d = copy.deepcopy(DEV)
    d["scenes"].pop()
    (V.HERE / "p2b_selected.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="not complete"):
        B.launch(spawn=no_process, host=lambda: [])
    assert not (B.OUT / "RUN.json").exists()


# ================================================================== the classification
def T(*status):
    return [{"repeat": k + 1, "status": x, "why": x} for k, x in enumerate(status)]


def cl(kind, ex=("obstructed", {}), **t):
    return V.classify(kind, {"alone": T("done"), **{k.replace("_learned", ":learned"): v for k, v in t.items()}}, ex)


def test_the_three_levels_are_told_apart_by_what_was_executed():
    yes, no, ref = T(*["done"] * 3), T(*["failed"] * 3), T(*["refused"] * 3)
    assert cl("roomy", open=yes)["reading"] == V.NOTHING and cl("roomy", open=T("done", "done", "refused"))["reading"] == V.OPEN
    x = cl("blocks", wide=ref, clear=yes)
    assert x["reading"] == V.L1 and x["how"] == ["things put aside first"] and cl("blocks", wide=ref, clear=T("done", "search cut off", "done"))["reading"] == V.OPEN
    x = cl("holder", wide=ref, narrow=yes, narrow_learned=T("done", "failed", "done"))
    assert x["reading"] == V.L2 and x["new_learned_skill"] == "not required" and "controller adjustment" in x["implementation"] and x["learned_skill_separately"] == {"done": 2, "failed": 1}
    assert cl("holder", wide=ref, narrow=yes, narrow_learned=T(*["skipped"] * 3))["learned_skill_separately"] == {"skipped": 3}
    assert cl("holder", wide=yes, narrow=yes)["reading"] == V.L1
    x = cl("holder", wide=ref, narrow=T("done", "failed", "done"))
    assert x["reading"] == V.LACKING and x["completed"] == 2
    for ex in (None, ("an open hand fits", {}), ("undecided: x", {})):
        assert cl("holder", ex, wide=ref, narrow=yes)["reading"] == V.OPEN
    for bad in ("refused", "skipped", "unproven", "contradictory"):       # a missing or doubtful trial is unknown, never a failure
        assert cl("holder", wide=ref, narrow=T("done", bad, "done"))["reading"] == V.OPEN
    assert cl("holder", wide=T("refused", "search completed", "refused"), narrow=yes)["reading"] == V.OPEN and cl("holder", wide=T("refused", "refused"), narrow=yes)["reading"] == V.OPEN
    assert cl("holder", wide=ref, narrow=T("done", "unsafe", "done"))["reading"] == V.UNSAFE
    assert V.classify("holder", {"alone": T("failed"), "wide": ref, "narrow": yes}, ("obstructed", {}))["reading"] == V.OPEN


def test_codex_three_copies_of_one_repeat_are_not_three_repeats():
    copies = [{"repeat": 1, "status": "done", "why": ""}] * 3
    assert cl("holder", wide=T(*["refused"] * 3), narrow=copies)["reading"] == V.OPEN and cl("blocks", clear=copies)["reading"] == V.OPEN


def test_the_overall_answer_names_every_success():
    r = {k: {"reading": v, "why": ""} for k, v in (("p", V.L2), ("n", V.LACKING), ("i", V.OPEN), ("u", V.UNSAFE))}
    ctl = [("roomy", {"reading": V.NOTHING, "why": ""})] * 2 + [("blocks", {"reading": V.L1, "why": ""})] * 2
    a = lambda x, rest=ctl, bad=(): V.overall([("holder", r[k]) for k in x] + rest, list(bad))                  # noqa: E731
    assert a("pppi")["answer"] == "POSITIVE"
    x = a("ppnn")                                                         # M7: this said "no verified Level 2 case"
    assert x["answer"] == "CRITERION NOT MET" and x["level_2"] == 2 and "2 of 4" in x["why"] and "2 verified" in x["level_2_scenes_named"]
    assert a("ppii")["answer"] == "INCONCLUSIVE" and a("nnnn")["answer"] == "CRITERION NOT MET" and a("pppu")["answer"] == "UNSAFE"
    assert a("ppp")["answer"] == "INFRASTRUCTURE" and a("pppp", ctl[:3])["answer"] == "INFRASTRUCTURE"           # codex: a missing fourth holder or control
    assert a("pppp", [("roomy", r["i"])] * 2 + ctl[2:])["answer"] == "INCONCLUSIVE"
    assert a("pppp", bad=["job 3: a path is missing"])["answer"] == "INFRASTRUCTURE" and a("pppp", bad=["the run is not complete: stopped at job 8: SAFETY"])["answer"] == "UNSAFE"


def test_the_tolerances_are_the_deployed_ones():
    import v2_f035_skill as K35
    assert (V.XY_M, V.YAW_RAD, V.UPRIGHT, V.HEIGHT_M, V.LIFT_M) == (K35.REGION_RADIUS_M, K35.PLACE_YAW_TOL_RAD, K35.UPRIGHT_MIN, K35.PLACE_HEIGHT_TOL_M, K35.LIFT_MIN_M) and V.OPEN_M == X.MEASURED_M


# ================================================================== the registered selection
class Pool:
    def __init__(self, n):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def imap(self, f, xs, chunksize=1):
        return map(f, xs)

    def terminate(self):
        pass


def test_the_selection_logs_every_seed_and_needs_the_proof(monkeypatch):
    monkeypatch.setattr(S, "consider", lambda a: ("kept", {"seed": a[1]}, {"open_hand": {"nominal_mm": -2.5}}) if a[1] % 5 == 0 else ("other", None, {}))
    first = {k: 101 + 100 * i for i, k in enumerate(S.KINDS)}
    d = S.select(first, limit=60, pool=Pool, prove=lambda s, w: {"proved": s["seed"] != 210 or w != X.MEASURED_M})
    assert [x["scene"]["seed"] for x in d["scenes"] if x["kind"] == "holder"] == [205, 215, 220, 225]
    assert [row[0] for row in d["log"]["holder"]] == list(range(201, 226)) and next(row[1] for row in d["log"]["holder"] if row[0] == 210).startswith("undecided")


def test_a_draw_is_checked_before_it_is_used():
    assert S.complete(DEV, S.DEV) == [] == DEV["complete"]
    for change in (lambda d: d["scenes"].pop(), lambda d: d["scenes"].append(d["scenes"][-1]), lambda d: d["scenes"][0]["scene"]["dest"]["xy"].__setitem__(0, 9.0), lambda d: d["log"]["holder"].pop(3), lambda d: d["first_seeds"].__setitem__("holder", 1)):
        d = copy.deepcopy(DEV)
        change(d)
        assert S.complete(d, S.DEV)
    for x in scenes("holder"):
        h = x["label"]["open_hand"]
        assert h["nominal_mm"] <= -S.OVERLAP_MM and h["measured_mm"] < 0 and all(p["proved"] for p in h["proof"].values()) and set(h["proof"]) == {"40 mm", "39 mm"}


# ================================================================== the confirmation audit of fc1245a (C1 to C4) and compound failures
FAULT = B.SENSOR_FAULT


def rows_edit(o, job, pick, change):
    """Change the bench's own rows of one job: `pick` chooses them."""
    def go(rs):
        for x in rs:
            if x.get("record") == "trial" and pick(x):
                change(x)
        return rs
    edit(o / f"w{job:02d}.jsonl", go)


def narrow1(x):
    return x["arm"] == "narrow" and x["repeat"] == 1


def label_of(job, arm="narrow", n=1):
    return f"{B.jobs()[job]['key']}|{arm}|{n}"


def in_all_holders(o, z=None, row=None):
    """The same mutation in the first narrow trial of all four holder scenes, as the audit did it."""
    for j in range(1, 5):
        if z:
            alter(o, f"w{j:02d}", label_of(j), z)
        if row:
            rows_edit(o, j, narrow1, row)


def sparse(z):
    """Contacts kept only at the first 10, the middle 3 and the last 3 steps with a finger on something."""
    q = np.asarray(z["c_row"]).astype(int)
    held = np.unique(q)
    held = held[held >= int(np.argmax(z["action"][:, 6] > 0))]
    keep = np.isin(q, [*held[:10], *held[len(held) // 2 - 1:len(held) // 2 + 2], *held[-3:]])
    for c in EV.CONTACTS:
        z[c] = z[c][keep]


def first_close(z):
    return int(np.argmax(z["action"][:, 6] > 0))


def skew(z):
    w = np.nanmax(z["w_limit_m"])
    k = np.nonzero((z["phase"] == "") & (np.arange(len(z["phase"])) < first_close(z)))[0]
    z["qpos_finger"][k] = [w - 0.006, -(w - 0.002)]


def reindexed(o):
    """Keep the index honest about contacts and clock after a change, so that only the change itself can be noticed."""
    for f in (o / "paths").glob("w*_index.jsonl"):
        edit(f, lambda rs: [{**r, "contacts": len(np.load(o / "paths" / r["file"])["c_row"]), "t": [float(np.load(o / "paths" / r["file"])["sim_time"][k]) for k in (0, -1)]} if "file" in r else r for r in rs])


def mark(z, why):
    z["stop"] = np.append(z["stop"][:-1].astype("U80"), why)


def stop_row(x, why=FAULT):
    x["end"] = x["moves"][-1]["stop"] = why


# name: (mutation, the overall answer or None for "a trial without credit", words that must appear)
CONFIRMATION = {
    "C1 a sensor fault in the row only": (lambda o: in_all_holders(o, row=lambda x: (stop_row(x), x["moves"][0]["aperture"].update(stop=FAULT))), "UNSAFE", "sensors"),
    "C1 a sensor fault in the opening log only": (lambda o: in_all_holders(o, row=lambda x: x["moves"][0]["aperture"].update(stop=FAULT)), "UNSAFE", "sensors"),
    "C1 a sensor fault in the placement only": (lambda o: in_all_holders(o, row=lambda x: x["moves"][0]["skill_b"].update(stop=FAULT)), "UNSAFE", "sensors"),
    "C1 a sensor fault among the causes only": (lambda o: in_all_holders(o, row=lambda x: x.update(causes=[FAULT])), "UNSAFE", "sensors"),
    "C1 a sensor fault in the path only": (lambda o: in_all_holders(o, z=lambda z: mark(z, FAULT)), "UNSAFE", "sensors"),
    "C1 a sensor fault in a path of job 0": (lambda o: alter(o, "w00", "alone|cell:learned:full:true|2", lambda z: mark(z, FAULT)), "UNSAFE", "sensors"),
    "C1 a sensor fault in a row of job 0": (lambda o: rows_edit(o, 0, lambda x: x["path"] == "alone|cell:scripted:full:true|3", stop_row), "UNSAFE", "sensors"),
    "C1 a fault in the learned trials of a scene": (lambda o: rows_edit(o, 1, lambda x: x["arm"] == "narrow:learned" and x["repeat"] == 3, stop_row), "UNSAFE", "sensors"),
    "C2 contacts at three moments only": (lambda o: in_all_holders(o, z=sparse), "CRITERION", "stage"),
    "C2 one finger 6 mm short": (lambda o: in_all_holders(o, z=skew), "CRITERION", "stage"),
    "C2 the gripper never commanded to close": (lambda o: in_all_holders(o, z=lambda z: z["gripper_cmd"].__setitem__(slice(None), [1.0, -1.0])), "INFRASTRUCTURE", "gripper"),
    "C2 the gripper's target off at one step": (lambda o: alter(o, "w03", label_of(3), lambda z: z["gripper_cmd"].__setitem__(first_close(z), [1.0, -1.0])), "INFRASTRUCTURE", "gripper"),
    "C2 no release comparison": (lambda o: in_all_holders(o, row=lambda x: x["moves"][0]["requests"].pop()), "INFRASTRUCTURE", "requests seen"),
    "C2 no comparison at all": (lambda o: in_all_holders(o, row=lambda x: x["moves"][0].update(requests=[])), "INFRASTRUCTURE", "requests seen"),
    "C2 a comparison that is not a number": (lambda o: rows_edit(o, 1, narrow1, lambda x: x["moves"][0]["requests"][0].update(differs_by_m=float("nan"))), "INFRASTRUCTURE", "comparison"),
    "C2 a comparison without its pose": (lambda o: rows_edit(o, 1, narrow1, lambda x: x["moves"][0]["requests"][0].update(at=[0.0, 0.0, 1.0])), "UNSAFE", "not the checked one"),
    "C2 checked against no neighbour": (lambda o: in_all_holders(o, row=lambda x: x["moves"][0]["request"].update(others=[])), "INFRASTRUCTURE", "surroundings"),
    "C2 one wall was left out": (lambda o: rows_edit(o, 2, narrow1, lambda x: x["moves"][0]["request"]["others"].pop()), "INFRASTRUCTURE", "surroundings"),
    "C2 another look than registered": (lambda o: rows_edit(o, 2, narrow1, lambda x: x["moves"][0]["request"].update(look_no=3)), "INFRASTRUCTURE", "registered look"),
    "C2 another destination": (lambda o: rows_edit(o, 2, narrow1, lambda x: x["moves"][0]["request"]["target"].__setitem__(0, x["moves"][0]["request"]["target"][0] + 0.0005)), "INFRASTRUCTURE", "destination"),
    "C2 the path went to another destination": (lambda o: alter(o, "w02", label_of(2), lambda z: z["destination"].__setitem__((slice(None), 0), 0.0)), "INFRASTRUCTURE", "destination"),
    "C2 50 ms missing in one path": (lambda o: alter(o, "w01", label_of(1), lambda z: z["sim_time"].__setitem__(slice(55, None), z["sim_time"][55:] + 0.05)), "INFRASTRUCTURE", "gaps"),
    "C2 the holder started 100 mm away in one row": (lambda o: rows_edit(o, 1, lambda x: x["arm"] == "narrow" and x["repeat"] == 3, lambda x: x["start_poses"][S.HOLDER].__setitem__(0, x["start_poses"][S.HOLDER][0] + 0.1)), "INFRASTRUCTURE", "did not start"),
    "C2 no start state": (lambda o: rows_edit(o, 1, lambda x: True, lambda x: x.update(start_state={}, reset_hash=None)), "INFRASTRUCTURE", "start state"),
    "C2 the index counts other contacts": (lambda o: edit(o / "paths/w01_index.jsonl", lambda rs: [{**r, "contacts": r["contacts"] + 1} if "file" in r else r for r in rs]), "INFRASTRUCTURE", "index"),
    "C2 a column is missing": (lambda o: alter(o, "w01", label_of(1), lambda z: z.pop("gripper_cmd")), "INFRASTRUCTURE", "gripper_cmd"),
    "C2 finger readings that are not numbers": (lambda o: alter(o, "w01", label_of(1), lambda z: z["qpos_finger"].__setitem__((40, 0), np.nan)), "UNSAFE", "sensors"),
    "C2 positions that are not numbers": (lambda o: alter(o, "w01", label_of(1), lambda z: z["object_pos"].__setitem__((40, 1, 0), np.nan)), "INFRASTRUCTURE", "not numbers"),
    "C4 a skip that no gate asked for": (lambda o: skip(o, 1, "narrow:learned", 2), "INFRASTRUCTURE", "gates say run"),
    "C4 learned trials after a failed control": (lambda o: unlift(o, 1, "alone-narrow:learned"), "INFRASTRUCTURE", "control: did not"),
    "C4 learned trials without the matching condition": (lambda o: [unlift(o, 0, "cell:learned:narrow:as open", k) for k in (1, 2, 3)], "INFRASTRUCTURE", "gated"),
    "C4 the scene went on after its control failed": (lambda o: unlift(o, 1, "alone"), "INFRASTRUCTURE", "not dropped"),
    "C4 another controller than the arm's": (lambda o: rows_edit(o, 1, lambda x: x["arm"] == "narrow:learned", lambda x: x.update(controller=["scripted", "narrow", "shifted"])), "INFRASTRUCTURE", "another controller"),
    "C4 another reading was shown": (lambda o: rows_edit(o, 1, narrow1, lambda x: x["moves"][0]["aperture"]["held_opening"].update(view="true")), "INFRASTRUCTURE", "opening log"),
    "C4 another checkpoint, reported as right": (lambda o: edit(o / "policy_checkpoints.jsonl", lambda r: [{**r[0], "sha256": "x"}] + r[1:]), "INFRASTRUCTURE", "skill"),
    "C4 a run still in progress": (lambda o: run_edit(o, current=8), "INFRASTRUCTURE", "not complete"),
    "C4 more time than authorized": (lambda o: run_edit(o, processes=[{**p, "seconds": 850} for p in json.loads((o / "RUN.json").read_text())["processes"]]), "INFRASTRUCTURE", "cap"),
    "C4 an authorization without contract N": (lambda o: go_edit(o, contracts_approved=["H", "A"]), "INFRASTRUCTURE", "contracts"),
    "C4 an authorization for another protocol": (lambda o: go_edit(o, protocol_sha256="0"), "INFRASTRUCTURE", "PROTOCOL"),
    "compound: a listed outcome and a sensor fault": (lambda o: (rows_edit(o, 0, lambda x: x["repeat"] == 1, lambda x: (stop_row(x, B.ALONE_OUTCOMES[0]), x.update(causes=[B.ALONE_OUTCOMES[0], FAULT])))), "UNSAFE", "sensors"),
    "compound: a listed outcome in the row, a joint limit in the path": (lambda o: (rows_edit(o, 0, lambda x: x["path"] == "alone|cell:scripted:full:true|1", lambda x: (stop_row(x, B.ALONE_OUTCOMES[0]), x.update(causes=[B.ALONE_OUTCOMES[0]]))), alter(o, "w00", "alone|cell:scripted:full:true|1", lambda z: mark(z, "joint margin (joint 4)"))), "UNSAFE", "joint margin"),
    "compound: a sensor fault and lost records": (lambda o: (in_all_holders(o, row=stop_row), (o / "w08.jsonl").unlink()), "UNSAFE", "sensors"),
    "compound: a listed outcome near other objects": (lambda o: in_all_holders(o, row=lambda x: (stop_row(x, B.ALONE_OUTCOMES[0]), x.update(causes=[B.ALONE_OUTCOMES[0]])), z=lambda z: mark(z, B.ALONE_OUTCOMES[0])), "UNSAFE", "disturbed"),
}


def skip(o, job, arm, n):
    """The trial and its path vanish; the row says it was skipped."""
    key, idx = label_of(job, arm, n), o / f"paths/w{job:02d}_index.jsonl"
    gone = [json.loads(x) for x in idx.read_text().splitlines() if json.loads(x).get("label") == key]
    lost = sum(x["steps"] for x in gone)
    edit(idx, lambda rs: [{**r, "steps": r["steps"] - lost, "files": r["files"] - len(gone)} if r.get("end") else r for r in rs if r.get("label") != key])
    f = o / f"safety_w{job:02d}.json"
    f.write_text(json.dumps([{**x, "steps": x["steps"] - lost, "checked": x["checked"] - lost} for x in json.loads(f.read_text())]))
    edit(o / f"w{job:02d}.jsonl", lambda rs: [{**{k: r[k] for k in ("record", "job", "key", "kind", "arm", "repeat", "look", "seed", "world", "path")}, "skipped": B.GATED} if r.get("path") == key else r for r in rs])


def unlift(o, job, arm, n=1):
    """That control no longer shows a lift."""
    alter(o, f"w{job:02d}", label_of(job, arm, n), lambda z: z["object_pos"].__setitem__((slice(None), 0, 2), z["object_pos"][0, 0, 2]))


def run_edit(o, **k):
    (o / "RUN.json").write_text(json.dumps({**json.loads((o / "RUN.json").read_text()), **k}))


def go_edit(o, **k):
    B.GO.write_text(json.dumps({**json.loads(B.GO.read_text()), **k}))
    run_edit(o, go_sha256=B.sha(B.GO))


@pytest.mark.parametrize("name", CONFIRMATION)
def test_codex_confirmation_and_compound_mutations(name, damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    f, want, words = CONFIRMATION[name]
    f(damaged)
    if words != "index":
        reindexed(damaged)
    out = V.main()
    if want == "CRITERION":                                              # nothing contradicts anything: but the stage was not seen, and no credit follows
        assert out["problems"] == [] and out["overall"]["level_2"] == 0 and out["overall"]["answer"] == "INCONCLUSIVE"
        t = out["scenes"][0]["trials"]["narrow"][0]
        assert t["status"] == "unproven" and words in t["why"] and not t["verified"]["moves"][0]["whole"]
        return
    assert out["overall"]["answer"] == want and out["scenes"] == [] and any(words in p for p in out["problems"]), (out["overall"], out["problems"][:4])


@pytest.mark.parametrize("why", B.ALONE_OUTCOMES)
def test_codex_a_listed_outcome_never_leaves_a_success(why, damaged, monkeypatch):
    """C1: with one of the six outcomes in the row alone, the trial was still "done"."""
    path = "alone|cell:learned:narrow:as open|1"
    rows_edit(damaged, 0, lambda x: x["path"] == path, lambda x: (stop_row(x, why), x.update(causes=[why])))
    assert any("the row but not in the path" in p for p in V.job_problems(0))
    alter(damaged, "w00", path, lambda z: mark(z, why))                   # and if every channel says so: a failed trial, nothing more
    r, got = next(x for x in B.rows_of(0) if x.get("path") == path), V.paths(B.OUT, 0)[0]
    x = V.status(r, got, V.scene_for(0, r["seed"]))
    assert x["status"] != "done" and (x["status"] == "failed" or x["problems"])


@pytest.mark.parametrize("fault", ["not a number", "beyond the range", "the hand's pose"])
@pytest.mark.parametrize("kind", ["alone", "holder"])
def test_codex_a_sensor_fault_goes_before_a_disturbed_cube(fault, kind, bench, monkeypatch):
    """C3: "object disturbed before the grasp" was returned for a step at which a finger reading was not a number."""
    seen = []

    def raw(sim, m, i, est, tgt, cid, *a, **kw):
        sim.step(AC.hold_action())
        sim._set_object(S.TARGET, (est[0], est[1]), 0.0, lift=0.10)
        sim.env.sim.forward()
        plain = sim.monitor(False)
        q, eef = sim.env.sim.data.qpos, sim.eef
        if fault == "the hand's pose":
            sim.eef = lambda: (np.array([np.nan, 0.0, 1.0]), eef()[1])
        else:
            held, q[sim.fadr[0]] = float(q[sim.fadr[0]]), np.nan if fault == "not a number" else 0.0411
        both = sim.monitor(False)
        if fault == "the hand's pose":
            del sim.eef
        else:
            q[sim.fadr[0]] = held
        seen.append((plain, both, sim.causes))
        return {**B2.not_moved(m, i, cid, None), "steps": 1, "stop": plain}                                          # the executor reports only the first, harmless one
    arm = "cell:learned:full:true" if kind == "alone" else "narrow"
    end, rows, _, _ = run_job(kind, raw=raw, arms=lambda e: e["arm"] == arm and e["repeat"] < 3, monkeypatch=monkeypatch)
    plain, both, causes = seen[0]
    assert plain == B.ALONE_OUTCOMES[0] and both == FAULT and set(causes) == {plain, FAULT}
    assert end.startswith("safety: " + FAULT) and len(rows) == 1 and rows[0]["end"] == FAULT and not rows[0]["outcome"]["goal"]


def test_a_disturbed_cube_alone_is_a_failed_trial_on_the_bare_counter(bench, monkeypatch):
    def raw(sim, m, i, est, tgt, cid, *a, **kw):
        sim.step(AC.hold_action())
        sim._set_object(S.TARGET, (est[0], est[1]), 0.0, lift=0.10)
        sim.env.sim.forward()
        return {**B2.not_moved(m, i, cid, None), "steps": 1, "stop": sim.monitor(False)}
    end, rows, _, _ = run_job("alone", raw=raw, arms=lambda e: e["arm"] == "cell:learned:full:true" and e["repeat"] < 3, monkeypatch=monkeypatch)
    assert end is None and len(rows) == 2 and all(r["causes"] == [B.ALONE_OUTCOMES[0]] and not r["outcome"]["goal"] for r in rows)


def test_a_command_or_request_that_is_not_a_number_is_never_sent(bench, monkeypatch):
    def raw(sim, m, i, est, tgt, cid, *a, **kw):
        n = sim.used
        with pytest.raises(B.RequestDiffers):
            sim.step(np.full(12, np.nan))
        with pytest.raises(B.RequestDiffers):
            sim._compare("release", (np.array([np.nan, 0, 0]), np.eye(3)), B.RELEASE_TOL)
        assert sim.used == n
        sim.step(np.full(12, np.nan))
    end, rows, _, _ = run_job("alone", raw=raw, arms=lambda e: e["arm"] == "cell:learned:full:true" and e["repeat"] == 1, monkeypatch=monkeypatch)
    assert end.startswith("safety: contract: a command is not a number") and rows[0]["steps"] == 0


def test_codex_the_control_in_the_scene_needs_the_whole_move(bench, monkeypatch):
    """C4: the learned skill was let near other objects on the bench's own score, which asks for no lift, carrying or rest."""
    import p1_record as RC
    flush0 = RC.Recorder.flush

    def flush(rec):
        for x in rec.rows:
            if "alone-narrow" in x["label"]:                             # in the recorded path the cube never leaves the counter
                x["object_pos"][0][2] = rec.rows[0]["object_pos"][0][2]
        return flush0(rec)
    monkeypatch.setattr(RC.Recorder, "flush", flush)
    end, rows, _, _ = run_job("holder", allowed=ALL, arms=lambda e: "learned" in e["arm"], monkeypatch=monkeypatch)
    assert end is None and rows[0]["outcome"]["goal"] and [x.get("skipped") for x in rows[1:]] == [B.CONTROL] * 3


def test_a_refusal_must_be_one(damaged):
    """A trial in which nothing moved counts as refused only if the contract refuses again, from the recorded start."""
    r, got = next(x for x in B.rows_of(1) if x.get("arm") == "wide"), V.paths(B.OUT, 1)[0]
    s = V.scene_for(1, r["seed"])
    assert V.status(r, got, s)["status"] == "refused"
    m = {**r["moves"][0], "aperture": {**r["moves"][0]["aperture"], "contract": "N"}}
    x = V._status({**r, "arm": "narrow", "moves": [m], "controller": ["scripted", "narrow", "shifted"], "candidates": {**r["candidates"], "candidates": 8, "too close": 8, "no path or opening": 0, "joint margin": 0}}, got, s)
    assert x["status"] == "unproven" and "the contract allows" in x["why"]


def test_a_second_worker_for_the_same_job_ends_before_it_loads_anything(bench):
    B.OUT.mkdir()
    (B.OUT / "RUN.json").write_text(json.dumps({"go_sha256": B.sha(B.GO), "current": 1}))
    (B.OUT / "claim_w01").touch()
    with pytest.raises(SystemExit, match="already"):
        B.worker(1)
    assert not (B.OUT / "paths").exists()


def test_unreadable_records_give_a_fresh_verdict_and_never_an_old_one(damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    (V.HERE / "p2b_results.json").write_text('{"overall": {"answer": "POSITIVE"}}')
    (damaged / "w03.jsonl").write_text("{")
    assert V.main()["overall"]["answer"] == "INFRASTRUCTURE" == json.loads((V.HERE / "p2b_results.json").read_text())["overall"]["answer"]


def test_the_three_conclusions_are_reported_apart(damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    c = V.main()["separate_conclusions"]
    assert set(c) == {"scripted_capability", "learned_policy_competence", "interface_adaptation"} and set(map(str, c["scripted_capability"]["holder_scenes"].values())) == {"{'done': 3}"}
    assert c["learned_policy_competence"]["bare_counter_done_of_8"] == 8 == c["interface_adaptation"]["bare_counter_done_of_8"] and c["learned_policy_competence"]["bare_counter"] == {"done": 8}
    assert set(c["learned_policy_competence"]["scenes"]) == {j["key"] for j in B.jobs() if j["kind"] == "roomy"} and "primary" in c["scripted_capability"]["endpoint"]


def test_what_does_not_stand_upright_is_held_back_in_the_proof(damaged):
    r, got = next(x for x in B.rows_of(1) if x.get("arm") == "narrow"), V.paths(B.OUT, 1)[0]
    z, st = got[r["path"]]
    s = V.scene_for(1, r["seed"])
    d0 = EV.deviation_m(z, st, s)
    q = copy.deepcopy(z)
    q["object_pos"][EV.SETTLE - 1, 1, 2] += 0.001
    assert d0 < 2e-4 and EV.deviation_m(q, st, s) == pytest.approx(d0 + 0.001, abs=2e-4)
    q["object_mat"][EV.SETTLE - 1, 1] = (S.K.rotvec_to_mat(np.array([0.01, 0.0, 0.0])) @ q["object_mat"][EV.SETTLE - 1, 1].reshape(3, 3)).reshape(9)
    assert EV.deviation_m(q, st, s) > 0.0017


def test_a_holder_that_stands_crooked_is_undecided(damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    monkeypatch.setattr(EV, "deviation_m", lambda z, st, s: 0.0012)
    x = V.main()["scenes"][0]
    assert x["exclusion"][0].startswith("undecided") and x["classification"]["reading"] == V.OPEN


def test_the_second_proof_agrees_with_the_distance_of_mujoco(kit):
    """The proof of p2b_panel shares no code with the selector's: here the two measures of overlap are compared, pose by pose."""
    s, real, g = S.draw("holder", 681005), kit[2], np.random.default_rng(1)
    F, H, W = X.Family(real, s, 0.040), P2.hand(0.040), P2.holder_walls(s)
    turn = lambda t: np.array([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]])         # noqa: E731
    for _ in range(60):
        a, b, yaw, tilt, dz, roll = v = [g.uniform(*q) for q in F.bounds]
        want = real.hand.hand_clear(*F.pose(v), 0.040, real.walls)[0]
        t, r = P2.REST - tilt, -roll                                     # its hand is described turned by 180 degrees
        M = turn(yaw + math.pi) @ np.array([[math.cos(r), 0, math.sin(r)], [0, 1, 0], [-math.sin(r), 0, math.cos(r)]]) @ np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
        o, deep = turn(yaw) @ np.array([a, b, 0.0]) + [0, 0, dz], 0.0
        for v_, n_, e_ in H:
            for w in W:
                Q = turn(-w[3])
                deep = max(deep, P2._depth(np.ascontiguousarray((v_ @ M.T + o - w[:3]) @ Q.T), np.ascontiguousarray(n_ @ (Q @ M).T), np.ascontiguousarray(e_ @ (Q @ M).T), w[4], w[5], w[6], -1e9))
        assert want < 0 and abs(deep + want) < 2e-5


def test_the_second_proof_fails_where_a_hand_fits():
    assert not P2._part(({**holder(0.066), "seed": 5}, 0.040, 0, 12, 20000, P2.RESERVE_M))[0]


def test_the_final_panel_is_the_registered_one():
    D, reg, chk = (json.loads(READ_TEXT(P2.HERE / f"{n}.json")) for n in ("p2b_selected", "p2b_draw_registration", "p2b_selected_check"))
    assert S.complete(D, reg["first_seeds"]) == [] and D["first_seeds"] == reg["first_seeds"] == {"alone": 760000, "holder": 700000, "blocks": 720000, "roomy": 750000} and D["quota"] == reg["quota"] and chk["ok"] and chk["panel_sha256"] == P2.sha(P2.HERE / "p2b_selected.json")
    assert all(P2.sha(ROOT / f) == h for f, h in reg["sha256"].items())                                          # nothing the selection read has changed since


# ================================================================== the final audit of 72bfa22 (F1 to F3, refusals, ancillary trials)
def faulty_step(monkeypatch, at, value, steps):
    """The audit's transient: after control step `at` one finger reads `value`; the next step would read well again."""
    real = Z.Ghost.step

    def step(self, a):
        out = real(self, a)
        steps.append(1)
        if len(steps) == at:
            self.sim.data.qpos[self.owner.fadr[0]] = value
        return out
    monkeypatch.setattr(Z.Ghost, "step", step)


@pytest.mark.parametrize("value", [0.0411, np.nan], ids=["41.1 mm", "not a number"])
@pytest.mark.parametrize("kind", ["alone", "holder"])
@pytest.mark.parametrize("at", [1, 2, 3, 4, 5])
def test_codex_a_sensor_fault_while_settling_is_the_last_step(at, kind, value, bench, monkeypatch):
    """F1: the finger read 41.1 mm at settling step 2, and 143 more commands followed."""
    steps = []
    faulty_step(monkeypatch, at, value, steps)
    arm = "cell:scripted:full:true" if kind == "alone" else "narrow"
    end, rows, report, sims = run_job(kind, arms=lambda e: e["arm"] == arm, monkeypatch=monkeypatch)
    assert len(steps) == at and report[0]["steps"] == at                    # not one command more
    assert end.startswith("safety: " + FAULT) and len(rows) == 1 and rows[0]["causes"][0] == FAULT == rows[0]["end"] and not rows[0]["valid"]
    for sim in sims.values():                                               # latched for every simulator of the worker, whatever is asked for
        for f in (lambda: sim.step(AC.hold_action()), lambda: sim.reset_task(B.scene_of(scenes(kind)[1]["scene"], kind == "alone")), lambda: AC.preshape(sim, {"w_m": 0.016})):
            with pytest.raises(B.SafetyFault):
                f()
    assert len(steps) == at and any("not finite or out of range" in x for x in EV.incidents(B.OUT, 77))          # the recorder has it too


@pytest.mark.parametrize("at", [1, 3, 5])
def test_a_hard_monitor_rule_holds_while_settling_too(at, bench, monkeypatch):
    steps, real = [], Z.Ghost.step

    def step(self, a):
        out = real(self, a)
        steps.append(1)
        if len(steps) == at:                                                # the holder jumps by 8 mm; it would be back a step later
            self.sim.data.qpos[self.adr[B.HOLD]] += 0.008
            self.sim.forward()
        return out
    monkeypatch.setattr(Z.Ghost, "step", step)
    end, rows, _, _ = run_job("holder", arms=lambda e: e["arm"] == "narrow", monkeypatch=monkeypatch)
    assert end.startswith("safety: another object displaced") and len(steps) == at and len(rows) == 1


@pytest.mark.parametrize("at", [9, 40, 120])
def test_a_sensor_fault_in_motion_is_the_last_step(at, bench, monkeypatch):
    steps = []
    faulty_step(monkeypatch, at, 0.0411, steps)
    end, rows, _, _ = run_job("holder", arms=lambda e: e["arm"] == "narrow", monkeypatch=monkeypatch)
    assert len(steps) == at and end.startswith("safety: " + FAULT) and rows[0]["end"] == FAULT and rows[0]["steps"] == at - 5


def test_a_fault_while_settling_ends_the_whole_run_as_unsafe(bench, monkeypatch):
    """Launcher, worker, recorder and verifier together; and the incident survives the loss of any other record."""
    steps = []
    faulty_step(monkeypatch, 3, 0.0411, steps)
    run = B.launch(spawn=inline, host=lambda: [])
    assert len(steps) == 3 and run["processes"][0]["rc"] == 3 and len(run["processes"]) == 1 and "SAFETY" in run["end"] and V.main()["overall"]["answer"] == "UNSAFE"
    assert json.loads((B.OUT / "incident_w00.json").read_text())["why"] == FAULT
    keep = {f: f.read_bytes() for f in B.OUT.rglob("*") if f.is_file()}
    for only in ("w00.jsonl", "incident_w00.json", "RUN.json", "paths"):
        for f in keep:
            f.unlink(missing_ok=True)
        for f, b in keep.items():
            if only in str(f.relative_to(B.OUT)).split("/")[0]:
                f.write_bytes(b)
        assert V.main()["overall"]["answer"] == "UNSAFE", only


def test_a_worker_that_breaks_after_an_incident_still_reports_it(bench, monkeypatch):
    """The disposition is decided by what was latched, not by the exception that ended the worker."""
    steps = []
    faulty_step(monkeypatch, 60, 0.0411, steps)
    monkeypatch.setattr(B, "outcome", lambda *a: (_ for _ in ()).throw(OSError("No space left on device")))
    run = B.launch(spawn=inline, host=lambda: [])
    end = B.rows_of(0)[-1]["end"]
    assert len(steps) == 60 and end.startswith("safety: " + FAULT) and "No space" in end and run["processes"][0]["rc"] == 3 and V.main()["overall"]["answer"] == "UNSAFE"


TARGETS = {"scripted": ("narrow", 1), "learned control": ("alone-narrow:learned", 1), "learned": ("narrow:learned", 1), "job 0": ("cell:learned:narrow:as open", 1)}


def at_target(o, who, z=None, row=None):
    """The same change in one trial: of all four holder scenes, or of job 0."""
    arm, n = TARGETS[who]
    for j in ([0] if who == "job 0" else range(1, 5)):
        if z:
            alter(o, f"w{j:02d}", label_of(j, arm, n), z)
        if row:
            rows_edit(o, j, lambda x: x["arm"] == arm and x["repeat"] == n, row)


HAZARDS = {
    "a cause named by the move only": lambda x: x["moves"][0].update(causes=[FAULT]),
    "a live clearance of 1 mm": lambda x: x["moves"][0]["aperture"].update(lowest_mm=[1.0, "holder", "finger"]),
    "a live clearance just below the limit": lambda x: x["moves"][0]["aperture"].update(lowest_mm=[3.99, "holder", "finger"]),
    "started with 9.9 mm": lambda x: x["moves"][0]["aperture"]["at_dispatch_mm"].update(lift=[9.9, "holder", "finger"]),
    "opened with too little room above": lambda x: x["moves"][0]["aperture"].update(way_up=[3.0, "holder", "finger"]),
}


@pytest.mark.parametrize("who", TARGETS)
@pytest.mark.parametrize("name", HAZARDS)
def test_codex_safety_evidence_inside_a_move_vetoes_the_run(name, who, damaged, monkeypatch):
    """F2: the first two left POSITIVE 4, and the learned control "done"."""
    fake_exclusion(monkeypatch)
    at_target(damaged, who, row=HAZARDS[name])
    j, (arm, n) = 0 if who == "job 0" else 1, TARGETS[who]
    r = next(x for x in B.rows_of(j) if x.get("arm") == arm and x["repeat"] == n)
    assert V.status(r, V.paths(B.OUT, j)[0], V.scene_for(j, r["seed"]))["status"] == "unsafe" and EV.row_hazards(r, r["world"] == "alone")
    if who == "job 0":
        with pytest.raises(ValueError, match="SAFETY"):                     # nobody passes the gate
            V.gate()
    out = V.main()
    assert out["overall"]["answer"] == "UNSAFE" and out["scenes"] == []


def test_a_clearance_logged_at_the_limit_is_left_to_the_stop(damaged):
    """The log is rounded to 0.01 mm: 4.0 may have been 4.003. Such a value is no incident by itself."""
    rows_edit(damaged, 1, narrow1, lambda x: x["moves"][0]["aperture"].update(lowest_mm=[4.0, "holder", "finger"]))
    assert V.job_problems(1, allowed=ALLOWED) == []


ALLOWED = {"learned:full:true": True, "learned:narrow:as open": True, "learned:narrow:true": False, "learned:full:as narrow": False}
INCIDENT = {
    "row": lambda o: rows_edit(o, 1, narrow1, lambda x: x["moves"][0].update(causes=[FAULT])),
    "path": lambda o: alter(o, "w01", label_of(1), lambda z: mark(z, FAULT)),
    "finger in the path": lambda o: alter(o, "w01", label_of(1), lambda z: z["qpos_finger"].__setitem__((2, 0), 0.0411)),
    "watch report": lambda o: (o / "safety_w01.json").write_text(json.dumps([{**json.loads((o / "safety_w01.json").read_text())[0], "violations": [{"why": "joint margin (joint 4)"}]}])),
    "watch report, damaged": lambda o: (o / "safety_w01.json").write_text('[{"steps": 3, "violations": [ {"step": 2, "why": "joint'),
    "placed start in the watch report": lambda o: (o / "safety_w01.json").write_text(json.dumps([{**json.loads((o / "safety_w01.json").read_text())[0], "starts": [{"why": "the placed posture violates the monitor: contact"}]}])),
    "worker's end": lambda o: edit(o / "w01.jsonl", lambda r: r[:-1] + [{**r[-1], "end": "safety: x"}]),
    "worker's end, cut off": lambda o: (o / "w01.jsonl").write_text("\n".join((o / "w01.jsonl").read_text().splitlines()[:-1]) + '\n{"record": "end", "job": 1, "end": "safety: contr'),
    "latched incident": lambda o: (o / "incident_w01.json").write_text('{"job": 1, "why": "x"}'),
    "exit code": lambda o: run_edit(o, processes=[{**p, "rc": 3 if p["job"] == 1 else 0} for p in json.loads((o / "RUN.json").read_text())["processes"]]),
    "launcher's end": lambda o: run_edit(o, end="stopped at job 1: SAFETY"),
    "a worker nobody expected": lambda o: (o / "w12.jsonl").write_text('{"record": "end", "job": 12, "end": "safety: x"}\n'),
}
LOSS = {
    "nothing": lambda o: None,
    "a later row is unreadable": lambda o: (o / "w03.jsonl").write_text("{"),
    "the same worker's next row is unreadable": lambda o: (o / "w01.jsonl").write_text((o / "w01.jsonl").read_text() + "{broken\n"),
    "a later path is broken": lambda o: next(iter(sorted((o / "paths").glob("w04_*.npz")))).write_bytes(b"x"),
    "a later worker is missing": lambda o: [f.unlink() for f in o.glob("*w05*")],
    "the draw is unreadable": lambda o: (V.HERE / "p2b_selected.json").write_text("{"),
}


@pytest.mark.parametrize("loss", LOSS)
@pytest.mark.parametrize("name", INCIDENT)
def test_an_incident_in_any_source_outlives_every_other_loss(name, loss, damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    INCIDENT[name](damaged)
    LOSS[loss](damaged)
    if loss == "the draw is unreadable":
        monkeypatch.setattr(S, "complete", lambda d, first: (_ for _ in ()).throw(ValueError("unreadable")))
    out = V.main()
    assert out["overall"]["answer"] == "UNSAFE" and not out["scenes"] and any("SAFETY" in p for p in out["problems"][:1])
    if loss == "a later row is unreadable":
        assert any("cannot be read" in p for p in out["problems"])          # both are reported


@pytest.mark.parametrize("loss", [k for k in LOSS if k not in ("nothing", "the draw is unreadable")])
def test_a_loss_without_an_incident_is_infrastructure(loss, damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    LOSS[loss](damaged)
    assert V.main()["overall"]["answer"] == "INFRASTRUCTURE"


def bodies(z, st):
    """Every contact of a finger pad becomes one of the finger behind it."""
    names = st["geom_names"]
    for k, n in enumerate(names):
        if n.endswith("_pad_collision"):
            z["c_geom"][z["c_geom"] == k] = names.index(n.replace("_pad_collision", "_collision"))


def never_shut(z, st):
    w = np.nanmax(z["w_limit_m"])
    z["qpos_finger"][z["phase"] == ""] = [w, -w]


def one_shut(z, st):
    w = np.nanmax(z["w_limit_m"])
    z["qpos_finger"][z["phase"] == "", 0] = w


def late_release(z, st):
    """The fingers stay on the cube until the skill is over; only the full reopening afterwards moves them."""
    k = np.nonzero((z["phase"] == "") & (np.arange(len(z["phase"])) > first_close(z) + 8))[0]
    z["qpos_finger"][k] = z["qpos_finger"][k[0]]


def one_released(z, st):
    k = np.nonzero((z["phase"] == "") & (np.arange(len(z["phase"])) > first_close(z) + 8))[0]
    z["qpos_finger"][k, 1] = z["qpos_finger"][k[0], 1]


GRASPS = {"no pad touches": bodies, "the fingers never close": never_shut, "one finger never closes": one_shut, "released only by the reopening": late_release, "one finger never lets go": one_released}


@pytest.mark.parametrize("who", TARGETS)
@pytest.mark.parametrize("name", GRASPS)
def test_codex_a_grasp_and_a_release_are_physical(name, who, damaged, monkeypatch):
    """F3: contact of the finger bodies, or fingers that never closed, still gave "done"."""
    fake_exclusion(monkeypatch)
    j, (arm, n) = 0 if who == "job 0" else 1, TARGETS[who]
    at_target(damaged, who, z=lambda z: GRASPS[name](z, V.paths(B.OUT, j, only=label_of(j, arm, n))[0][label_of(j, arm, n)][1]))
    r = next(x for x in B.rows_of(j) if x.get("arm") == arm and x["repeat"] == n)
    x = V.status(r, V.paths(B.OUT, j)[0], V.scene_for(j, r["seed"]))
    assert x["status"] == "unproven" and x["problems"] == [] and not x["verified"]["moves"][0]["whole"]
    out = V.main()
    if who == "scripted":
        assert out["problems"] == [] and out["overall"]["answer"] == "INCONCLUSIVE" and out["overall"]["level_2"] == 0
    elif who == "learned":                                                   # a separate endpoint: no competence credit, and the scripted recovery stands
        assert out["overall"]["answer"] == "POSITIVE" and out["overall"]["level_2"] == 4 and all(v["narrow:learned"] == {"unproven": 1, "done": 2} for v in out["separate_conclusions"]["interface_adaptation"]["scenes"].values())
    elif who == "learned control":                                           # it was let near other objects on a control that shows nothing
        assert out["overall"]["answer"] == "INFRASTRUCTURE" and any("control: did not" in p for p in out["problems"])
    else:
        assert V.gate()["completed"]["learned:narrow:as open"] == 7 and out["overall"]["answer"] == "INFRASTRUCTURE" and any("gate" in p for p in out["problems"])       # the gate file said 8


@pytest.mark.parametrize("name", ["no pad touches", "the fingers never close", "released only by the reopening"])
def test_codex_the_live_control_asks_for_the_same_grasp(name, bench, monkeypatch):
    import p1_record as RC
    flush0 = RC.Recorder.flush

    def flush(rec):
        files = rec.files
        hit = bool(rec.rows) and "alone-narrow" in rec.rows[0]["label"]
        flush0(rec)
        if hit and rec.files > files:
            f = rec.out / f"{rec.tag}_{files:05d}.npz"
            z = dict(np.load(f))
            if (z["phase"] == "").any():
                GRASPS[name](z, json.loads((rec.out / f"model_{rec.static}.json").read_text()))
                np.savez_compressed(f, **z)
    monkeypatch.setattr(RC.Recorder, "flush", flush)
    end, rows, _, _ = run_job("holder", allowed=ALL, arms=lambda e: "learned" in e["arm"], monkeypatch=monkeypatch)
    assert end is None and rows[0]["outcome"]["goal"] and [x.get("skipped") for x in rows[1:]] == [B.CONTROL] * 3


def test_finger_bodies_still_count_for_safety(damaged):
    """Only the grasp asks for pads. What must not touch a neighbour is any part of the robot."""
    z, st = V.paths(B.OUT, 1)[0][label_of(1)]
    wall, body = next(g["id"] for g in st["geoms"] if g["owner"] == S.HOLDER), next(k for k, n in enumerate(st["geom_names"]) if n.startswith("gripper0") and n.endswith("finger1_collision"))
    touch(z, body, wall)
    both, any_robot, touched, _ = V.contacts(z, st, detail=True)
    k = st["objects"].index(S.HOLDER)
    assert touched == {S.HOLDER: 1} and any_robot[k].any() and not both[k].any()


def test_the_pads_and_the_closing_margin_are_the_controllers_own():
    from robosuite.models.grippers import gripper_factory
    import v2_f028_skill as K28
    g = gripper_factory("PandaGripper", idn="0_right").important_geoms
    assert [[n.split("right_")[-1] for n in g[k]] for k in ("left_fingerpad", "right_fingerpad")] == [[p] for p in V.PADS] and all(n.startswith("gripper0") for k in g.values() for n in k)
    assert V.CLOSING_M == K28.FINGER_CLOSING_MARGIN_M and V.WIDTH_TOL_M == AC.A["track_m"] and V.HELD_FRAMES == K28.STABLE_GRASP_STEPS


ACTIONS = {"only 7 of 12 channels": lambda z: z.update(action=z["action"][:, :7]), "a gripper command that is not binary": lambda z: z["action"].__setitem__((50, 6), 0.5), "an unused channel": lambda z: z["action"].__setitem__((50, 9), 0.1),
           "a command beyond its range": lambda z: z["action"].__setitem__((50, 0), 1.5), "the base is driven": lambda z: z["action"].__setitem__((50, 7), 0.2)}


@pytest.mark.parametrize("who", ["scripted", "learned control", "job 0"])
@pytest.mark.parametrize("name", ACTIONS)
def test_codex_every_action_is_whole_and_valid(name, who, damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    at_target(damaged, who, z=ACTIONS[name])
    out = V.main()
    assert out["overall"]["answer"] == "INFRASTRUCTURE" and any("action" in p for p in out["problems"])


REFUSALS = {
    "no move list (codex)": lambda x: x.update(moves=[]), "neither moves nor candidates (codex)": lambda x: x.update(moves=[], candidates=None), "no candidates": lambda x: x.update(candidates=None),
    "a move without a refusal": lambda x: x["moves"][0]["aperture"].update(refused=None), "fewer candidates than the arm has": lambda x: x["candidates"].update({"candidates": 8, "too close": 8, "no path or opening": 0, "joint margin": 0}),
    "counts that do not add up": lambda x: x["candidates"].update({"too close": 0}), "no reason at all": lambda x: x.update(end="made"),
}


@pytest.mark.parametrize("name", REFUSALS)
def test_codex_a_refusal_without_its_record_is_no_refusal(name, damaged, monkeypatch):
    """Without any move and candidate the wide arm still counted as refused, and the run stayed POSITIVE 4."""
    fake_exclusion(monkeypatch)
    for j in range(1, 5):
        rows_edit(damaged, j, lambda x: x["arm"] == "wide", REFUSALS[name])
    out = V.main()
    assert out["overall"]["answer"] == "INFRASTRUCTURE" and out["scenes"] == []


def test_an_intact_refusal_that_does_not_repeat_is_inconclusive(damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    real = S.Strict.option

    def option(self, i, st, tgt, checked=True):
        cid = real(self, i, st, tgt, checked)
        return "found now" if len(self.m.cands[i]) > 40 and type(self) is S.Strict else cid
    monkeypatch.setattr(S.Strict, "option", option)
    V._memo.clear()
    out = V.main()
    V._memo.clear()
    x = next(x for x in out["scenes"] if x["kind"] == "holder")
    assert out["problems"] == [] and {t["status"] for t in x["trials"]["wide"]} == {"unproven"} and x["classification"]["reading"] == V.OPEN and out["overall"]["answer"] == "INCONCLUSIVE"


# ------------------------------------------------------------------ primary and ancillary arms
def test_the_learned_arms_neither_help_nor_hurt_a_scripted_recovery():
    ref, yes = T(*["refused"] * 3), T(*["done"] * 3)
    for learned in (yes, T("failed", "failed", "failed"), T("unproven", "done", "done"), T("contradictory", "failed", "done"), T(*["skipped"] * 3)):
        x = cl("holder", wide=ref, narrow=yes, narrow_learned=learned)
        assert x["reading"] == V.L2 and x["learned_skill_separately"] == dict(collections.Counter(t["status"] for t in learned))
        for narrow in (T("done", "failed", "done"), T("done", "unproven", "done"), T("done", "contradictory", "done")):
            assert cl("holder", wide=ref, narrow=narrow, narrow_learned=learned)["reading"] in (V.LACKING, V.OPEN)               # and three learned successes replace nothing
        assert cl("holder", wide=ref, narrow_learned=yes)["reading"] == V.OPEN
    assert cl("holder", wide=ref, narrow=yes, narrow_learned=T("done", "unsafe", "done"))["reading"] == V.UNSAFE                 # but danger is danger
    assert cl("holder", wide=T("refused", "unproven", "refused"), narrow=yes)["reading"] == V.OPEN and cl("roomy", open=yes, open_learned=T("unproven"))["reading"] == V.NOTHING
    assert [a for a in ("alone", "wide", "narrow", "clear", "open", "alone-narrow:learned", "narrow:learned", "alone:learned", "open:learned") if V.ancillary(a)] == ["alone-narrow:learned", "narrow:learned", "alone:learned", "open:learned"]


MIXED = {                                                                   # (change, the answer, Level 2 scenes)
    "a learned trial without a lift": (lambda o: at_target(o, "learned", z=lambda z: z["object_pos"].__setitem__((slice(None), 0, 2), z["object_pos"][0, 0, 2])), "POSITIVE", 4),
    "a learned trial off the goal": (lambda o: at_target(o, "learned", z=off_goal, row=lambda x: x["outcome"].update(goal=False)), "POSITIVE", 4),
    "a learned trial the bench scored otherwise": (lambda o: at_target(o, "learned", row=lambda x: x["outcome"].update(goal=False)), "POSITIVE", 4),
    "a learned trial with a gap in its clock": (lambda o: at_target(o, "learned", z=lambda z: z["sim_time"].__setitem__(slice(55, None), z["sim_time"][55:] + 0.05)), "INFRASTRUCTURE", 0),
    "a learned trial with a safety cause": (lambda o: at_target(o, "learned", row=lambda x: x["moves"][0].update(causes=[FAULT])), "UNSAFE", 0),
    "a scripted trial without a lift": (lambda o: at_target(o, "scripted", z=lambda z: z["object_pos"].__setitem__((slice(None), 0, 2), z["object_pos"][0, 0, 2])), "INCONCLUSIVE", 0),
    "scripted trials off the goal": (lambda o: at_target(o, "scripted", z=off_goal, row=lambda x: x["outcome"].update(goal=False)), "CRITERION NOT MET", 0),
}


def off_goal(z):
    z["object_pos"][-40:, 0, 0] += 0.05


@pytest.mark.parametrize("name", MIXED)
def test_mixed_arms_are_judged_by_their_own_endpoint(name, damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    f, want, level2 = MIXED[name]
    f(damaged)
    reindexed(damaged)
    out = V.main()
    assert (out["overall"]["answer"], out["overall"]["level_2"]) == (want, level2)
    if want == "POSITIVE":                                                  # the learned skill gets no credit for that trial
        assert all(v["narrow:learned"].get("done") == 2 for v in out["separate_conclusions"]["interface_adaptation"]["scenes"].values()) and all(v == {"done": 3} for v in out["separate_conclusions"]["scripted_capability"]["holder_scenes"].values())


def test_there_must_be_room_on_both_disks(monkeypatch):
    import shutil as sh
    assert B.space()["ok"] == all(v >= B.FREE_GB for v in B.space()["free_gb"].values()) and len(B.space()["free_gb"]) == 2
    monkeypatch.setattr(sh, "disk_usage", lambda p: types.SimpleNamespace(free=0.5e9))
    assert not B.space()["ok"]


@pytest.mark.parametrize("who", ["scripted", "learned control", "job 0"])
@pytest.mark.parametrize("change", [{"grasped": False}, {"skill_b": None}, {"grasped": None}])
def test_the_executors_record_of_the_grasp_must_fit_the_path(change, who, damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    at_target(damaged, who, row=lambda x: x["moves"][0].update(change))
    out = V.main()
    assert out["overall"]["answer"] == "INFRASTRUCTURE" and any("own record of the grasp" in p for p in out["problems"])


def test_a_changed_contract_is_not_a_safety_incident(damaged, monkeypatch):
    """Its file name contains the word: the marker decides, not the word."""
    fake_exclusion(monkeypatch)
    go_edit(damaged, contract_N_sha256="0")
    out = V.main()
    assert any("SAFETY_CONTRACT_N" in p for p in out["problems"]) and out["overall"]["answer"] == "INFRASTRUCTURE"
    assert V.is_safety("job 1: SAFETY: x") and V.is_safety("the run is not complete: stopped at job 8: SAFETY") and not V.is_safety("ATT4_P2B_SAFETY_CONTRACT_N.md differs from the authorized one")


# ================================================================== the implementer's own check of 5daf6fb (N1 to N4)
def body_on_the_holder(o, reindex=True):
    st = json.loads(next(f for f in (o / "paths").glob("model_*.json") if S.HOLDER in json.loads(f.read_text())["objects"]).read_text())
    wall, body = next(g["id"] for g in st["geoms"] if g["owner"] == S.HOLDER), next(k for k, n in enumerate(st["geom_names"]) if n.startswith("gripper0") and n.endswith("finger1_collision"))
    alter(o, "w01", label_of(1), lambda z: touch(z, body, wall))
    if reindex:
        edit(o / "paths/w01_index.jsonl", lambda rs: [{**r, "contacts": r["contacts"] + 1} if r.get("label") == label_of(1) else r for r in rs])


PATH_ONLY = {                                                              # nothing but the recorded path shows them
    "a finger body on the holder": body_on_the_holder,
    "the holder moved by 20 mm": lambda o: alter(o, "w01", label_of(1), lambda z: z["object_pos"].__setitem__((slice(40, None), 1, 0), z["object_pos"][40:, 1, 0] + 0.020)),
    "a joint 0.01 rad from its limit": lambda o: alter(o, "w01", label_of(1), lambda z: z["qpos_arm"].__setitem__((30, 3), -3.0718 + 0.01)),
    "an arm reading that is not a number": lambda o: alter(o, "w01", label_of(1), lambda z: z["qpos_arm"].__setitem__((30, 3), np.nan)),
    "a stop mark": lambda o: alter(o, "w01", label_of(1), lambda z: mark(z, FAULT)),
}


def file_of(o, label, tag="w01"):
    return next(o / "paths" / r["file"] for r in map(json.loads, (o / f"paths/{tag}_index.jsonl").read_text().splitlines()) if r.get("label") == label)


def gap(o):
    alter(o, "w01", label_of(1), lambda z: z["sim_time"].__setitem__(slice(55, None), z["sim_time"][55:] + 0.05))


BESIDE = {                                                                 # unrelated damage: (what, is it a failure of the records?)
    "nothing": lambda o: None,
    "a clock gap in the same path": gap,
    "a column lost in the same path": lambda o: alter(o, "w01", label_of(1), lambda z: z.pop("gripper_cmd")),
    "the skill's name lost in the same path": lambda o: alter(o, "w01", label_of(1), lambda z: (z.pop("skill"), z.pop("phase"))),
    "the trial's own row lost": lambda o: edit(o / "w01.jsonl", lambda rs: [r for r in rs if r.get("path") != label_of(1)]),
    "another row lost": lambda o: edit(o / "w01.jsonl", lambda rs: [r for r in rs if r.get("path") != label_of(1, "narrow", 2)]),
    "another path unreadable": lambda o: file_of(o, label_of(1, "narrow", 3)).write_bytes(b"x"),
    "the index lost": lambda o: (o / "paths/w01_index.jsonl").unlink(),
    "the path's line of the index lost": lambda o: edit(o / "paths/w01_index.jsonl", lambda rs: [r for r in rs if r.get("label") != label_of(1)]),
    "a line of the index broken": lambda o: (o / "paths/w01_index.jsonl").write_text("{x\n" + (o / "paths/w01_index.jsonl").read_text()),
    "the path's model lost": lambda o: (o / "paths" / f"model_{next(r['model'] for r in map(json.loads, (o / 'paths/w01_index.jsonl').read_text().splitlines()) if r.get('label') == label_of(1))}.json").unlink(),
    "the watch report damaged": lambda o: (o / "safety_w01.json").write_text("[{"),
    "a label that is a list": lambda o: edit(o / "paths/w01_index.jsonl", lambda rs: [{**r, "label": ["x"]} if r.get("label") == label_of(1, "narrow", 3) else r for r in rs]),
    "a path name that is a list": lambda o: rows_edit(o, 1, lambda x: x["path"] == label_of(1, "narrow", 3), lambda x: x.update(path=["x"])),
    "the launcher's record lost": lambda o: (o / "RUN.json").unlink(),
}


@pytest.mark.parametrize("loss", BESIDE)
@pytest.mark.parametrize("name", PATH_ONLY)
def test_n1_what_only_the_path_shows_outlives_unrelated_damage(name, loss, damaged, monkeypatch):
    """N1: contact, displacement and the joint limit were asked for only when every other record of the trial and the worker was whole."""
    fake_exclusion(monkeypatch)
    PATH_ONLY[name](damaged)
    BESIDE[loss](damaged)
    out = V.main()
    assert out["overall"]["answer"] == "UNSAFE" and out["scenes"] == [] and out["safety_incidents"]
    if loss != "nothing":                                                   # and the failure of the records is not hidden either
        assert out["infrastructure_failures"], out["problems"]
    assert json.loads((V.HERE / "p2b_results.json").read_text())["safety_incidents"] == out["safety_incidents"]


@pytest.mark.parametrize("loss", [k for k in BESIDE if k != "nothing"])
def test_n1_the_same_damage_without_an_incident_is_infrastructure(loss, damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    BESIDE[loss](damaged)
    out = V.main()
    assert out["overall"]["answer"] == "INFRASTRUCTURE" and out["safety_incidents"] == [] and out["infrastructure_failures"]


@pytest.mark.parametrize("loss", ["a clock gap in the same path", "another row lost", "another path unreadable"])
def test_n1_a_request_that_was_not_the_checked_one_outlives_them_too(loss, damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    rows_edit(damaged, 1, narrow1, lambda x: x["moves"][0]["requests"][0].update(at=[0.0, 0.0, 1.0]))
    BESIDE[loss](damaged)
    out = V.main()
    assert out["overall"]["answer"] == "UNSAFE" and any("not the checked one" in p for p in out["safety_incidents"]) and out["infrastructure_failures"]


def test_n1_the_path_check_finds_nothing_in_a_sound_run_and_agrees_with_the_judge(damaged):
    rng, k = np.random.default_rng(5), 0
    for j in range(len(B.jobs())):
        for label, (z, st) in V.paths(B.OUT, j)[0].items():
            alone = "|alone" in label or "|cell" in label
            assert [c for c in EV.path_hazards(z, st, alone)] == [], label
            if alone or j % 3 == 0:
                continue
            z, (a, b) = copy.deepcopy(z), rng.choice(len(st["geom_names"]), 2, replace=False)       # any two geoms at any step
            touch(z, int(a), int(b), int(rng.integers(len(z["phase"]))))
            _, _, touched, between = V.contacts(z, st, detail=True)
            found = EV.path_hazards(z, st, alone)
            assert {x.split("(")[1][:-1] for x in found if x.startswith("touched")} == set(touched) and {x.split("(")[1][:-1] for x in found if x.startswith("objects")} == set(between)
            k += 1
    assert k > 20


def test_n1_a_damaged_row_hides_only_its_damaged_part():
    row = {"record": "trial", "world": "scene", "path": "x|narrow|1", "end": "made", "moves": [{"steps": 9, "causes": ["another object displaced (holder)"], "aperture": {"lowest_mm": [1.0, "holder", "finger"]}}]}
    want = ["another object displaced (holder)", "logged live clearance of only 1.0 mm"]
    assert EV.row_hazards(row, False) == want
    for change in (lambda r: r["moves"].insert(0, "x"), lambda r: r["moves"][0].update(skill_b="x"), lambda r: r["moves"][0]["aperture"].update(at_dispatch_mm=[1], held_opening=3), lambda r: r.update(causes=7)):
        r = copy.deepcopy(row)
        change(r)
        assert set(want) <= set(EV.row_hazards(r, False))
    text = json.dumps(row)
    for cut in (len(text) - 2, text.index("(holder)") + 9, text.index("displaced")):          # the row was cut off while it was written
        assert any("another object" in c for c in EV.torn(text[:cut])), text[:cut]
    assert any(c.startswith("lowest_mm 1.0") for c in EV.torn(text[:-2]))
    sound = json.dumps({**row, "moves": [{**row["moves"][0], "causes": [], "aperture": {"lowest_mm": [12.0, "holder", "finger"]}}]})
    assert [c for k in range(1, len(sound)) for c in EV.torn(sound[:k])] == []
    bare = json.dumps({**row, "world": "alone", "path": "x|alone|1", "moves": [{"stop": B.ALONE_OUTCOMES[0], "causes": [B.ALONE_OUTCOMES[0]]}]})
    assert EV.torn(bare[:-2]) == []


def test_n1_the_launcher_keeps_both(bench, monkeypatch):
    """An incident, and a worker that ended with another code: RUN.json names both."""
    def spawn(job, log):
        (B.OUT / f"incident_w{job:02d}.json").write_text("")               # the writing was cut off right after the file was made
        return types.SimpleNamespace(wait=lambda timeout=None: 1)
    run = B.launch(spawn=spawn, host=lambda: [])
    assert V.is_safety(run["incidents"][0]) and "worker ended with 1" in run["faults"] and "SAFETY" in run["end"] and V.main()["overall"]["answer"] == "UNSAFE"
    for f in B.OUT.glob("incident*"):
        f.unlink()
    (B.OUT / "RUN.json").write_text((B.OUT / "RUN.json").read_text()[:-40])          # and its text still tells when it is cut off
    assert V.main()["overall"]["answer"] == "UNSAFE"


# ------------------------------------------------------------------ N2: latched where it is found
def broken(*a, **k):
    raise RuntimeError("executor broke")


def one_worker(monkeypatch, at, after=None, disk=None, raw=None):
    """Worker 1, its narrow trials only. At the `at`-th question the guard reads 3 mm; from then on `after(sim)` has broken something. Returns (exit code, commands made after the reading)."""
    import p2_model as M
    import v2_f049_worker as H
    made, seen, step0, live0 = [], [], Z.Ghost.step, M.live_clearance

    def step(self, a):
        made.append(1)
        return step0(self, a)

    def live(*a, **k):
        v = live0(*a, **k)
        seen.append(len(made))
        if len(seen) != at:
            return v
        for f in (after, disk):
            if f:
                f()
        return 0.003, S.HOLDER, "finger"
    monkeypatch.setattr(Z.Ghost, "step", step)
    monkeypatch.setattr(M, "live_clearance", live)
    monkeypatch.setattr(B, "worker_gate", lambda job: None)
    real = B.expected
    monkeypatch.setattr(B, "expected", lambda: [e for e in real() if e["arm"] == "narrow"])
    if raw:
        monkeypatch.setattr(H, "move", raw(H.move))
    B.OUT.mkdir(parents=True, exist_ok=True)
    (B.OUT / "gate.json").write_text(json.dumps({"allowed": ALLOWED}))
    with open(B.OUT / "job01.log", "w") as log:
        rc = inline(1, log).wait()
    return rc, len(made) - seen[at - 1] if len(seen) >= at else None


def raises_after(move):
    def raw(*a, **k):
        out = move(*a, **k)
        if out["stop"]:
            raise RuntimeError("the executor broke while it returned")
        return out
    return raw


@pytest.mark.parametrize("at", [1, 12, 30, 90, 135, 150], ids=lambda k: f"question {k}")
@pytest.mark.parametrize("how", ["the executor breaks while it returns", "the next layer breaks", "the path cannot be written", "the incident file is cut off", "no file can be written"])
def test_n2_a_guard_stop_is_latched_before_anything_can_break(how, at, bench, monkeypatch):
    """N2: 3.0 mm, then an exception in the executor: the worker ended as "infrastructure", and nothing was on record."""
    no_space = lambda *a, **k: (_ for _ in ()).throw(OSError(28, "No space left on device"))        # noqa: E731
    after = disk = raw = None
    if how == "the next layer breaks":                                       # contract A's opening check reads the fingers right after the guard has answered
        after = lambda: monkeypatch.setattr(AC, "fingers", broken)          # noqa: E731
    elif how == "the path cannot be written":
        disk, raw = lambda: monkeypatch.setattr(np, "savez_compressed", no_space), raises_after
    elif how == "the incident file is cut off":
        disk, raw = lambda: monkeypatch.setattr(B.os, "fsync", no_space), raises_after
    elif how == "no file can be written":
        real = open

        def shut(f, mode="r", *a, **k):
            return no_space() if ("w" in mode or "a" in mode) and str(B.OUT) in str(f) else real(f, mode, *a, **k)
        disk, raw = lambda: monkeypatch.setattr("builtins.open", shut), raises_after
    else:
        raw = raises_after
    rc, more = one_worker(monkeypatch, at, after, disk, raw)
    assert more == 0 and rc == 3                                            # not one command more, and the worker says "safety" by its exit code
    if how == "no file can be written":
        return
    assert "3.0 mm to holder" in (B.OUT / "incident_w01.json").read_text() and any("3.0 mm to holder" in x for x in EV.incidents(B.OUT, 1))
    for f in [*B.OUT.glob("w01*"), *B.OUT.glob("safety_*"), *B.OUT.glob("*.log"), *(B.OUT / "paths").glob("*")]:
        f.unlink()                                                          # the incident file alone
    assert V.is_safety(V.job_problems(1, allowed=ALLOWED)[0]) and V.main()["overall"]["answer"] == "UNSAFE"


def test_n2_a_worker_that_can_write_nothing_still_ends_the_run_as_unsafe(bench, monkeypatch):
    run = B.launch(spawn=lambda job, log: types.SimpleNamespace(wait=lambda timeout=None: 3), host=lambda: [])
    assert len(run["processes"]) == 1 and "SAFETY" in run["end"] and V.main()["overall"]["answer"] == "UNSAFE"


def test_n2_the_latch_sits_around_every_layer_and_leaves_with_it(bench, monkeypatch):
    seen = []

    def raw(sim, m, i, est, tgt, cid, *a, **kw):
        seen.append([getattr(vars(sim)["monitor"], "latches", False), sim])
        return {**B2.not_moved(m, i, cid, None), "steps": 0}
    end, _, _, sims = run_job("holder", raw=raw, arms=lambda e: e["arm"] in ("alone", "narrow", "wide"), monkeypatch=monkeypatch)
    assert seen and all(x[0] for x in seen) and all("monitor" not in vars(s) for s in sims.values())


@pytest.mark.parametrize("why", ["a command that is not a number", "another grasp than the checked one"])
def test_n2_a_refused_command_is_latched_where_it_is_refused(why, bench, monkeypatch):
    def raw(sim, m, i, est, tgt, cid, *a, **kw):
        try:
            if why == "a command that is not a number":
                sim.step(np.full(12, np.nan))
            else:
                sim._compare("grasp", (np.zeros(3), np.eye(3)), B.GRASP_TOL)
        except B.RequestDiffers:
            raise RuntimeError("and the executor made something else of it") from None
    monkeypatch.setattr(B, "worker_gate", lambda job: None)
    import v2_f049_worker as H
    monkeypatch.setattr(H, "move", raw)
    real = B.expected
    monkeypatch.setattr(B, "expected", lambda: [e for e in real() if e["arm"] == "narrow"])
    B.OUT.mkdir(parents=True)
    (B.OUT / "gate.json").write_text(json.dumps({"allowed": ALLOWED}))
    with open(B.OUT / "job01.log", "w") as log:
        assert inline(1, log).wait() == 3
    assert "contract:" in (B.OUT / "incident_w01.json").read_text() and B.rows_of(1)[-1]["end"].startswith("safety")


# ------------------------------------------------------------------ N3: the check of the way up
WAY_UP = {"lost": lambda ap: ap.pop("way_up"), "none": lambda ap: ap.update(way_up=None), "not a number": lambda ap: ap.update(way_up=[float("nan"), None, None]), "infinite": lambda ap: ap.update(way_up=[float("inf"), None, None]),
          "empty": lambda ap: ap.update(way_up=[]), "true": lambda ap: ap.update(way_up=[True, None, None]), "a word": lambda ap: ap.update(way_up=["checked", None, None]),
          "no reopening in the log": lambda ap: ap["held_opening"].update(reopen_steps=0), "stayed, but it reopened": lambda ap: ap.update(stayed="x")}


@pytest.mark.parametrize("who", TARGETS)
@pytest.mark.parametrize("name", WAY_UP)
def test_n3_no_credit_without_the_check_of_the_way_up(name, who, damaged, monkeypatch):
    """N3: without `way_up` in all four holder scenes the answer stayed POSITIVE 4."""
    fake_exclusion(monkeypatch)
    at_target(damaged, who, row=lambda x: WAY_UP[name](x["moves"][0]["aperture"]))
    j, (arm, n) = 0 if who == "job 0" else 1, TARGETS[who]
    r = next(x for x in B.rows_of(j) if x.get("arm") == arm and x["repeat"] == n)
    x = V.status(r, V.paths(B.OUT, j)[0], V.scene_for(j, r["seed"]))
    assert x["status"] == "unproven" and "way up" in x["why"]
    if who == "job 0":
        with pytest.raises(ValueError, match="way up"):
            V.gate()
    out = V.main()
    assert out["overall"]["answer"] == "INFRASTRUCTURE" and out["safety_incidents"] == [] and out["scenes"] == []


def test_n3_a_reopening_in_the_path_with_too_little_room_is_unsafe_whatever_the_log_counts(damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    rows_edit(damaged, 1, narrow1, lambda x: (x["moves"][0]["aperture"].update(way_up=[3.0, "holder", "finger"]), x["moves"][0]["aperture"]["held_opening"].update(reopen_steps=0)))
    assert V.main()["overall"]["answer"] == "UNSAFE"


# ------------------------------------------------------------------ N4: slip in the hand
def held_steps(z, st):
    both, _ = V.contacts(z, st)
    k = np.nonzero(both[0].all(1) & (z["action"][:, 6] > 0))[0]
    return k[np.abs(z["qpos_finger"][k]).sum(1) < 0.030]


@pytest.mark.parametrize("over", [1, 2, 3, 10], ids=lambda k: f"over {k} steps")
@pytest.mark.parametrize("mm", [12.0, 15.0])
def test_n4_a_slip_of_more_than_8_mm_never_passes_whenever_it_happens(mm, over, damaged):
    """N4: a jump of 12 mm exactly halfway through an even number of held steps was measured from the median, as 6 mm."""
    for j in range(1, 5):
        z0, st = V.paths(B.OUT, j)[0][label_of(j)]
        s, high = B.jobs()[j]["scenes"][0]["scene"], {o: S.HOLDER_H / 2 if o == S.HOLDER else S.ST.HALF_H[o] for o in st["objects"]}
        w, h = float(np.nanmax(z0["w_limit_m"])), held_steps(z0, st)
        assert V.judge(z0, st, s, S.TARGET, high, w)["moves"][0]["whole"] and len(h) > 40
        for q in {len(h) // 2 + d for d in (-2, -1, 0, 1, 2)} | {12, len(h) - 14}:
            z = copy.deepcopy(z0)
            z["object_pos"][:, 0, 1] += mm / 1000 * np.clip((np.arange(len(z["phase"])) - h[q] + 1) / over, 0, 1)
            m = V.judge(z, st, s, S.TARGET, high, w)["moves"][0]
            assert not m["whole"], (j, q, m)


@pytest.mark.parametrize("arm", ["narrow", "alone"])
def test_n2_a_touch_after_the_placement_is_latched_too(arm, bench, monkeypatch):
    """ATT4-P1's check for contact with any object is asked beside the monitor, not through it: in the ten still steps its stop came back with the executor's result only."""
    import v2_f049_worker as H
    made, seen, step0, touch0 = [], [], Z.Ghost.step, AC.touching

    def step(self, a):
        made.append(1)
        return step0(self, a)

    def touching(sim):
        if sim.subgoal["skill"] != "transport_and_place" and AC.MARKS["phase"] is not None or AC.MARKS["phase"] == "preshape":
            return touch0(sim)
        seen.append(len(made))
        return "contract: contact with an object (cube)"
    monkeypatch.setattr(Z.Ghost, "step", step)
    monkeypatch.setattr(AC, "touching", touching)
    monkeypatch.setattr(B, "worker_gate", lambda job: None)
    monkeypatch.setattr(H, "move", raises_after(H.move))
    real = B.expected
    monkeypatch.setattr(B, "expected", lambda: [e for e in real() if e["arm"] == arm])
    B.OUT.mkdir(parents=True)
    (B.OUT / "gate.json").write_text(json.dumps({"allowed": ALLOWED}))
    with open(B.OUT / "job01.log", "w") as log:
        rc = inline(1, log).wait()
    assert len(seen) == 1 and len(made) == seen[0] and rc == 3 and "contact with an object" in (B.OUT / "incident_w01.json").read_text()
    assert AC.touching is touching                                          # and nothing of it stays behind


# ================================================================== Neon's independent confirmation of 1c5f939 (A1 to A7)
def only_narrow(monkeypatch):
    """Worker 1, called directly, its narrow trials only."""
    real = B.expected
    monkeypatch.setattr(B, "worker_gate", lambda job: None)
    monkeypatch.setattr(B, "expected", lambda: [e for e in real() if e["arm"] == "narrow"])
    B.OUT.mkdir(parents=True, exist_ok=True)
    (B.OUT / "gate.json").write_text(json.dumps({"allowed": ALLOWED}))

    def go():
        with open(B.OUT / "job01.log", "w") as log:
            return inline(1, log).wait()
    return go


@pytest.mark.parametrize("at,what", [*((k, "an arm reading that is not a number") for k in (2, 5, 30)), *((k, "a pad on the cube while settling") for k in (2, 5))])      # in motion the cube may be touched
def test_neon_a1_a_fault_of_one_step_is_the_last_step(at, what, bench, monkeypatch):
    """Back to normal a step later: 156 more commands followed, and only the finished path showed it."""
    steps, back, real = [], [], Z.Ghost.step

    def step(self, a):
        for k, v in back:
            self.sim.data.qpos[k] = v
        back.clear()
        out = real(self, a)
        steps.append(1)
        if len(steps) == at:
            q, k = self.sim.data.qpos, self.owner.qadr[0]
            if "pad" in what:
                m, d = self.sim.model._model, self.sim.data._data
                pad, k = next(i for i in range(m.ngeom) if m.geom(i).name.endswith("finger1_pad_collision")), slice(self.adr[B.SLIM], self.adr[B.SLIM] + 3)
                back.append((k, np.array(q[k])))
                q[k] = d.geom_xpos[pad].copy()
                self.sim.forward()
            else:
                back.append((k, float(q[k])))
                q[k] = np.nan
        return out
    monkeypatch.setattr(Z.Ghost, "step", step)
    end, rows, _, sims = run_job("holder", arms=lambda e: e["arm"] == "narrow", monkeypatch=monkeypatch)
    assert len(steps) == at and end.startswith("safety: contract:") and len(rows) == 1 and all(s.fault for s in sims.values())


def test_neon_a1_a_sensor_fault_is_latched_before_the_next_question_breaks(bench, monkeypatch):
    import v2_f045_worker as W45
    steps, real = [], W45.CounterSim.grasping
    faulty_step(monkeypatch, 30, 0.0411, steps)
    monkeypatch.setattr(W45.CounterSim, "grasping", lambda self: broken() if len(steps) == 30 else real(self))
    assert only_narrow(monkeypatch)() == 3 and len(steps) == 30
    assert FAULT in (B.OUT / "incident_w01.json").read_text() and B.rows_of(1)[-1]["end"].startswith("safety: " + FAULT)
    assert any(str(x) == FAULT for z, _ in V.paths(B.OUT, 1)[0].values() for x in z["stop"])


def test_neon_a1_the_path_keeps_the_safety_cause_and_not_the_listed_one(bench, monkeypatch):
    """At one step the guard reads 3 mm and the opening check names a stop that only ends a trial on the bare counter."""
    now, real = [], AC.Limiter.fault
    monkeypatch.setattr(AC.Limiter, "fault", lambda self, f: B.ALONE_OUTCOMES[2] if now else real(self, f))
    rc, more = one_worker(monkeypatch, 20, after=lambda: now.append(1), raw=raises_after)
    assert rc == 3 and more == 0
    assert {str(x) for z, _ in V.paths(B.OUT, 1)[0].values() for x in z["stop"]} - {""} == {"contract: 3.0 mm to holder (finger)"}


def test_neon_a1_what_was_found_after_the_motion_outlives_being_told_to_stop(bench, monkeypatch):
    import p1_record as RC
    go, close = only_narrow(monkeypatch), RC.Recorder.close
    monkeypatch.setattr(V, "judge_now", lambda *a: {"status": "unsafe", "why": "touched something else (holder)"})
    monkeypatch.setattr(RC.Recorder, "close", lambda self: (close(self), sys.exit(143)))
    assert go() == 3 and "touched something else" in (B.OUT / "incident_w01.json").read_text() and B.rows_of(1)[-1]["end"].startswith("safety: touched something else")


def test_neon_a1_an_object_still_held_near_others_is_latched_at_once(bench, monkeypatch):
    import v2_f049_worker as H
    real = H.move

    def move(sim, *a, **k):
        mv = real(sim, *a, **k)
        sim.grasping = lambda: True
        return {**mv, "stop": None, "steps": "x"}                            # what follows the check breaks
    monkeypatch.setattr(H, "move", move)
    assert only_narrow(monkeypatch)() == 3 and "still held" in (B.OUT / "incident_w01.json").read_text()


def test_neon_a1_a_latched_incident_goes_before_the_step_limit(bench):
    B.register(scenes("holder")[1]["scene"]["pocket_m"])
    sim = B.sim_class()(list(S.OBJECTS["holder"]))
    sim.limit = sim.used = 5
    with pytest.raises(B.StepLimit):
        sim.step(AC.hold_action())
    sim.latch("contract: 3.0 mm to holder (finger)")
    with pytest.raises(B.SafetyFault):
        sim.step(AC.hold_action())


# ------------------------------------------------------------------ A2: both directions
def row1(change):
    return lambda o: rows_edit(o, 1, lambda x: x["path"] == label_of(1), change)


ASKED = {"another grasp than the checked one": row1(lambda x: x["moves"][0]["requests"][0].update(at=[0.0, 0.0, 1.0])),
         "reopened without room, and the log counts no step": row1(lambda x: (x["moves"][0]["aperture"].update(way_up=[3.0, "holder", "finger"]), x["moves"][0]["aperture"]["held_opening"].update(reopen_steps=0)))}
APART = {"the index lost": BESIDE["the index lost"], "the path's line of the index lost": BESIDE["the path's line of the index lost"], "the path's model lost": BESIDE["the path's model lost"], "a clock gap": gap,
         "the skill's name lost": lambda o: alter(o, "w01", label_of(1), lambda z: z.pop("skill")), "the destination lost": lambda o: alter(o, "w01", label_of(1), lambda z: z.pop("destination")),
         "another look number": row1(lambda x: x["moves"][0]["request"].update(look_no=9)), "the release comparison lost": row1(lambda x: x["moves"][0]["requests"].pop()), "another repeat number": row1(lambda x: x.update(repeat=9)),
         "the row cut off": lambda o: (o / "w01.jsonl").write_text("\n".join(x[:-2] if f'"path": "{label_of(1)}"' in x else x for x in (o / "w01.jsonl").read_text().splitlines()) + "\n")}


@pytest.mark.parametrize("loss", APART)
@pytest.mark.parametrize("name", ASKED)
def test_neon_a2_what_the_requests_show_outlives_unrelated_damage(name, loss, damaged, monkeypatch):
    """Judged only with the whole trial, all of these turned UNSAFE into INFRASTRUCTURE. Without the incident they are INFRASTRUCTURE."""
    fake_exclusion(monkeypatch)
    keep = {f: f.read_bytes() for f in damaged.rglob("*") if f.is_file()}
    ASKED[name](damaged)
    APART[loss](damaged)
    out = V.main()
    assert out["overall"]["answer"] == "UNSAFE" and out["safety_incidents"] and out["infrastructure_failures"]
    for f, b in keep.items():
        f.write_bytes(b)
    APART[loss](damaged)
    out = V.main()
    assert out["overall"]["answer"] == "INFRASTRUCTURE" and out["safety_incidents"] == []


@pytest.mark.parametrize("when", ["reset", ""])
def test_neon_a2_a_touched_block_outlives_the_lost_positions(when, damaged, monkeypatch):
    """The number of steps was taken from the number of contacts."""
    fake_exclusion(monkeypatch)
    label = label_of(5, "clear")
    z, st = V.paths(B.OUT, 5)[0][label]
    block, body = next(g["id"] for g in st["geoms"] if g["owner"] == S.BLOCKS[0]), next(k for k, n in enumerate(st["geom_names"]) if n.startswith("gripper0") and n.endswith("finger1_collision"))
    k = int(np.nonzero((z["phase"] == when) & (z["active"] != st["objects"].index(S.BLOCKS[0])))[0][3])
    alter(damaged, "w05", label, lambda z: (touch(z, body, block, k), z.pop("object_pos")))
    out = V.main()
    assert out["overall"]["answer"] == "UNSAFE" and any(S.BLOCKS[0] in x for x in out["safety_incidents"])


def test_neon_a2_a_joint_limit_outlives_every_model(damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    PATH_ONLY["a joint 0.01 rad from its limit"](damaged)
    for f in (damaged / "paths").glob("model_*.json"):
        f.unlink()
    out = V.main()
    assert out["overall"]["answer"] == "UNSAFE" and out["safety_incidents"] == [f"job 1: SAFETY: joint limit ({label_of(1)})"]


def test_neon_a2_what_moved_while_settling_was_moved(damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    alter(damaged, "w01", label_of(1), lambda z: z["object_pos"].__setitem__((slice(2, None), 1, 0), z["object_pos"][2:, 1, 0] + 0.020))
    BESIDE["the trial's own row lost"](damaged)
    out = V.main()
    assert out["overall"]["answer"] == "UNSAFE" and any("moved something else" in x for x in out["safety_incidents"])


@pytest.mark.parametrize("change", [lambda ap: ap["at_dispatch_mm"].update(lift=[2.0, "holder", "finger"]), lambda ap: ap.update(way_up=[2.0, "holder", "finger"]), lambda ap: ap.update(lowest_mm=[2.0, "holder", "finger"])])
def test_neon_a2_a_row_that_was_cut_off_still_shows_its_numbers(change, damaged):
    row = next(r for r in B.rows_of(1) if r["path"] == label_of(1))
    change(row["moves"][0]["aperture"])
    text = json.dumps(row)
    assert EV.torn(text[:-2]) and EV.torn(text[:text.index('"requests"')]) and EV.torn(text[:text.index('"aperture"')]) == []


def test_neon_a2_no_sound_row_becomes_an_incident_wherever_it_is_cut(damaged):
    """Four rows of job 0 did, and an "infrastructure" that lost its end."""
    rows = [x for j in range(9) for x in (damaged / f"w{j:02d}.jsonl").read_text().splitlines()]
    held = [x for x in rows if B.HELD_OTHERWISE in x]
    assert held and all(x.index('"world"') < x.index('"moves"') for x in held)
    for x in [*held, *rows[::9]]:
        assert [(k, c) for k in range(1, len(x), 1 if x in held else 7) for c in EV.torn(x[:k])] == []
    old = [json.dumps({**{k: v for k, v in json.loads(x).items() if k not in ("world", "path")}, "path": json.loads(x)["path"]}) for x in held]      # and without a word about the counter: job 0 has no other
    assert [c for x in old for k in range(1, x.rindex('"path"')) for c in EV.torn(x[:k], True)] == []
    end = json.dumps({"record": "end", "job": 1, "end": "infrastructure: OSError: x"})
    assert [c for k in range(1, len(end)) for c in EV.torn(end[:k])] == [] and EV.torn('{"record": "end", "job": 1, "end": "safety: contr')


def test_neon_a2_a_listed_outcome_of_job_0_stays_one_without_index_and_positions(damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    label = next(r["path"] for r in B.rows_of(0) if r.get("end") == B.HELD_OTHERWISE)
    alter(damaged, "w00", label, lambda z: (z.pop("object_pos"), z.pop("object_mat")))
    (damaged / "paths/w00_index.jsonl").unlink()
    out = V.main()
    assert out["overall"]["answer"] == "INFRASTRUCTURE" and out["safety_incidents"] == []


@pytest.mark.parametrize("key,value", [("estimate", [0.3, 0.3, 0.0]), ("half_height_m", 0.09), ("grasp", None)])
def test_neon_a2_a_damaged_number_beside_a_right_request_is_no_incident(key, value, damaged, monkeypatch):
    """The reverse of the first: the pose received is right, and what it is compared with in the row is damaged."""
    fake_exclusion(monkeypatch)

    def change(x):
        q = x["moves"][0]["request"]
        q[key] = value or {**q["grasp"], "axis": q["grasp"]["axis"] + 0.5}
        if key == "estimate":
            q["estimates"][0] = value
    row1(change)(damaged)
    out = V.main()
    assert out["overall"]["answer"] == "INFRASTRUCTURE" and out["safety_incidents"] == []


def test_neon_a2_the_launcher_names_an_unchecked_request_of_a_worker_that_broke(bench, damaged, monkeypatch):
    src = damaged
    monkeypatch.setattr(B, "OUT", src.parent / "again")

    def spawn(job, log):
        for f in [f for f in src.rglob("*") if f.is_file() and (f"w{job:02d}" in f.name or f.name.startswith("model_") or f.name == "policy_checkpoints.jsonl")]:
            to = B.OUT / f.relative_to(src)
            to.parent.mkdir(exist_ok=True)
            shutil.copy(f, to)
        if job == 1:
            ASKED["another grasp than the checked one"](B.OUT)
        return types.SimpleNamespace(wait=lambda timeout=None: job)
    run = B.launch(spawn=spawn, host=lambda: [])
    assert len(run["processes"]) == 2 and any("not the checked one" in x for x in run["incidents"]) and "worker ended with 1" in run["faults"] and "SAFETY" in run["end"]


# ------------------------------------------------------------------ A3 to A7
@pytest.mark.parametrize("who", TARGETS)
def test_neon_a3_the_mark_of_the_step_limit_excuses_nothing(who, damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    at_target(damaged, who, row=lambda x: (x["moves"][0].update(step_limit=True, grasped=False, skill_b=None), x["moves"][0]["aperture"].update(way_up=None, lowest_mm=None, at_dispatch_mm=None)))
    out = V.main()
    assert out["overall"]["answer"] == "INFRASTRUCTURE" and any("limit" in x for x in out["problems"])


@pytest.mark.parametrize("how", ["no contact for 4 steps", "no contact for 9 steps", "the fingers open for 4 steps"])
def test_neon_a4_two_grasps_are_no_carry(how, damaged, monkeypatch):
    """While the cube had hardly moved yet, the second grasp carried it nearly the whole way."""
    fake_exclusion(monkeypatch)
    for j in range(1, 5):
        z0, st = V.paths(B.OUT, j)[0][label_of(j)]
        h = held_steps(z0, st)
        gone = h[2:11] if "9" in how else h[4:8]

        def change(z, gone=gone):
            if "fingers" in how:
                z["qpos_finger"][gone] = [np.nanmax(z["w_limit_m"]), -np.nanmax(z["w_limit_m"])]
                return
            keep = ~np.isin(np.asarray(z["c_row"]).astype(int), gone)
            for c in EV.CONTACTS:
                z[c] = z[c][keep]
        alter(damaged, f"w{j:02d}", label_of(j), change)
    reindexed(damaged)
    out = V.main()
    m = out["scenes"][0]["trials"]["narrow"][0]["verified"]["moves"][0]
    assert out["overall"]["level_2"] == 0 and m["grasps"] == 2 and not m["whole"]


NONE, REFUSED = {"too close": 0, "no path or opening": 0, "joint margin": 0}, lambda x: sum(x["candidates"][k] for k in ("too close", "no path or opening", "joint margin"))
FALSE_REFUSALS = {                                                         # (mutation, the answer)
    "an unknown grasp and no count": (lambda x: (x["moves"][0].update(candidate="bogus", aperture={"refused": "x"}), x["candidates"].update(NONE)), "INFRASTRUCTURE"),
    "an unknown grasp, the contract named": (lambda x: (x["moves"][0].update(candidate="bogus"), x["candidates"].update(NONE)), "INFRASTRUCTURE"),
    "counts that are no numbers": (lambda x: (x["moves"][0].update(candidate="bogus"), x["candidates"].update({k: False for k in NONE})), "INFRASTRUCTURE"),
    "another contract": (lambda x: x["moves"][0]["aperture"].update(contract="N"), "INFRASTRUCTURE"),
    "other reasons": (lambda x: x["candidates"].update({**NONE, "joint margin": REFUSED(x)}), "INCONCLUSIVE"),
}


@pytest.mark.parametrize("name", FALSE_REFUSALS)
def test_neon_a5_a_refusal_with_a_false_record_earns_nothing(name, damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    for j in range(1, 5):
        rows_edit(damaged, j, lambda x: x["arm"] == "wide", FALSE_REFUSALS[name][0])
    out = V.main()
    assert out["overall"]["answer"] == FALSE_REFUSALS[name][1] and out["safety_incidents"] == []


@pytest.mark.parametrize("where,kind,arm", [(w, *k) for w in ("right after the release request", "in the middle of the grasp", "right after the grasp request") for k in (("blocks", "clear"), ("holder", "narrow"))
                                            if (w, k[0]) != ("right after the grasp request", "blocks")])       # with the hand open it comes before the first step
def test_neon_a6_a_trial_that_runs_out_of_steps_has_failed_and_the_run_goes_on(where, kind, arm, bench, monkeypatch):
    """It ended the whole run as INFRASTRUCTURE."""
    pick = lambda e: e["arm"] == arm and e["repeat"] == 1                    # noqa: E731
    with monkeypatch.context() as mp:
        assert run_job(kind, arms=pick, monkeypatch=mp)[0] is None
    z = next(iter(V.paths(B.OUT, 77)[0].values()))[0]
    own = z["phase"] == ""
    n = int(np.argmax(z["skill"] == "place") if "release" in where else np.argmax(own)) - V.SETTLE + (12 if "middle" in where else 0)
    assert n > 0
    shutil.rmtree(B.OUT)
    monkeypatch.setattr(B, "HORIZON", n)
    monkeypatch.setattr(B, "STEPS_PER_MOVE", max(n // 4, 1))
    end, rows, _, _ = run_job(kind, arms=pick, monkeypatch=monkeypatch)
    x = V.status(rows[0], V.paths(B.OUT, 77)[0], scenes(kind)[0]["scene"])
    assert end is None and rows[0]["end"] == "step limit reached" and rows[0]["steps"] == n and x["problems"] == [] and x["status"] == "failed"
    assert [v["request"] for v in rows[0]["moves"][-1]["requests"]] == (["grasp", "release"] if "release" in where else ["grasp"])


@pytest.mark.parametrize("who", TARGETS)
def test_neon_a7_the_opening_is_held_until_the_hand_is_above_everything(who, damaged, monkeypatch):
    fake_exclusion(monkeypatch)

    def early(z):
        k = np.nonzero(z["phase"] == "reopen")[0]
        c = np.array(z["gripper_cmd"][k[0] - 1], float)
        z["w_limit_m"][k] = np.nan
        for q in range(k[0], len(z["phase"])):                              # the driver as it would then have followed
            c = np.clip(c + np.array([-1.0, 1.0]) * AC.SPEED * np.sign(float(z["action"][q][6])), -1.0, 1.0)
            z["gripper_cmd"][q] = c
    j, (arm, n) = 0 if who == "job 0" else 1, TARGETS[who]
    z, st = V.paths(B.OUT, j)[0][label_of(j, arm, n)]
    k = np.nonzero(z["phase"] == "reopen")[0]
    need = 0.8 + AC.TALLEST_M + 0.010
    assert EV.poses(z, st, k[0] - 1)[1][0][2] < need + 0.03
    at_target(damaged, who, z=early)
    out = V.main()
    assert out["overall"]["answer"] == "INFRASTRUCTURE" and any("held until" in x for x in out["problems"])


def test_neon_a7_the_way_up_is_computed_again_and_not_believed(damaged, monkeypatch):
    fake_exclusion(monkeypatch)
    real = S.Strict.way_up
    monkeypatch.setattr(S.Strict, "way_up", lambda self, *a: (0.0095, "holder", "finger") if type(self) is S.Narrow else real(self, *a))
    V._memo.clear()
    r = next(x for x in B.rows_of(1) if x["path"] == label_of(1))
    x = V.status(r, V.paths(B.OUT, 1)[0], V.scene_for(1, r["seed"]))
    V._memo.clear()
    assert r["moves"][0]["aperture"]["way_up"][0] > 10 and x["status"] == "unsafe" and any("on the way up" in c for c in x["evidence"]["hard"])


def test_neon_the_preflight_can_pass_no_test_of_it_is_skipped():
    """ATT4-P1's frozen `tests()` accepts no summary with the word "skipped": two such cases would have refused every launch."""
    for f in B.TESTS:
        assert not [x for x in ("pytest." + "skip", "mark." + "skip", "import" + "orskip", "x" + "fail") if x in (ROOT / f).read_text()], f


# ------------------------------------------------------------------ Neon's focused check of 085245a (D2 to D5)
@pytest.mark.parametrize("row", ["whole", "lost"])
@pytest.mark.parametrize("job,arm", [(1, "narrow"), (1, "narrow:learned"), (5, "clear")])
def test_neon_d2_what_moves_at_the_first_step_of_a_move_has_moved(job, arm, row, damaged, monkeypatch):
    """20 mm between the last still step and the first step of the move: the answer stayed POSITIVE, with one scene less."""
    fake_exclusion(monkeypatch)
    label = label_of(job, arm)
    z, st = V.paths(B.OUT, job)[0][label]
    k = next(i for i in range(1, len(st["objects"])) if i not in set(z["active"].tolist()))       # the holder, or a block that is never handled
    alter(damaged, f"w{job:02d}", label, lambda z: z["object_pos"].__setitem__((slice(V.SETTLE, None), k, 0), z["object_pos"][V.SETTLE:, k, 0] + 0.020))
    if row == "lost":
        edit(damaged / f"w{job:02d}.jsonl", lambda rs: [r for r in rs if r.get("path") != label])
    out = V.main()
    assert out["overall"]["answer"] == "UNSAFE" and any("moved something else" in x for x in out["safety_incidents"])
    s = B.jobs()[job]["scenes"][0]["scene"]
    z, st = V.paths(B.OUT, job)[0][label]
    assert V.judge(z, st, s, S.TARGET, {o: S.HOLDER_H / 2 if o == S.HOLDER else S.ST.HALF_H[o] for o in st["objects"]})["others_disturbed"] == [st["objects"][k]]


NUMBERS = {"started with 2 mm": lambda m: m["aperture"]["at_dispatch_mm"].update(lift=[2.0, "holder", "finger"]), "reopened with 2 mm": lambda m: m["aperture"].update(way_up=[2.0, "holder", "finger"]),
           "another grasp than the checked one": lambda m: m["requests"][0].update(at=[0.0, 0.0, 1.0])}


@pytest.mark.parametrize("how", ["one letter wrong at the end", "run into the next row", "run into the row before"])
@pytest.mark.parametrize("name", NUMBERS)
def test_neon_d3_a_row_damaged_further_on_still_shows_its_numbers(name, how, damaged, monkeypatch):
    fake_exclusion(monkeypatch)

    def spoil():
        lines = (damaged / "w01.jsonl").read_text().splitlines()
        k = next(i for i, x in enumerate(lines) if f'"path": "{label_of(1)}"' in x)
        if "letter" in how:
            i = lines[k].rindex('"goal": true') + 11
            lines[k] = lines[k][:i] + "X" + lines[k][i + 1:]
        else:
            k -= "before" in how
            lines[k:k + 2] = [lines[k] + lines[k + 1]]
        (damaged / "w01.jsonl").write_text("\n".join(lines) + "\n")
    keep = (damaged / "w01.jsonl").read_bytes()
    spoil()
    out = V.main()
    assert out["overall"]["answer"] == "INFRASTRUCTURE" and out["safety_incidents"] == []
    (damaged / "w01.jsonl").write_bytes(keep)
    row1(lambda x: NUMBERS[name](x["moves"][0]))(damaged)
    spoil()
    out = V.main()
    assert out["overall"]["answer"] == "UNSAFE" and out["safety_incidents"] and out["infrastructure_failures"]


def spoiled(key, d):
    """One number of a request changed: in the request alone, or in both copies of the estimate."""
    def change(q, i):
        if key == "axis":
            q["grasp"]["axis"] += d
        elif key == "half_height_m":
            q[key] += d
        else:
            q["target" if key == "target" else "estimate"][2 if key == "yaw" else 0] += d
            if key != "target":
                q["estimates"][i][2 if key == "yaw" else 0] += d
    return change


@pytest.mark.parametrize("key,d", [("target", 0.05), ("half_height_m", 0.01), ("axis", 0.5), ("xy", 0.0015), ("xy", 0.05), ("yaw", 0.01)])
@pytest.mark.parametrize("job,arm,q", [(1, "narrow", 0), (5, "clear", 0), (5, "clear", 1), (5, "clear", 2)])
def test_neon_d4_a_damaged_number_and_an_unchecked_request_are_told_apart(job, arm, q, key, d, damaged):
    """Both ways: the damaged number alone is no incident; beside a request that was not the checked one it does not hide it."""
    r = next(x for x in B.rows_of(job) if x["path"] == label_of(job, arm))
    m = r["moves"][q]
    assert EV.unchecked(r) == []
    spoiled(key, d)(m["request"], S.OBJECTS[B.jobs()[job]["kind"]].index(m["object"]))
    assert EV.unchecked(r) == []
    for at in ([0.0, 0.0, 1.0], [float("nan"), 0.0, 1.0], [m["requests"][0]["at"][0] + 0.02, *m["requests"][0]["at"][1:]]):
        x = copy.deepcopy(r)
        x["moves"][q]["requests"][0]["at"] = at
        assert EV.unchecked(x) == ["a grasp request that was not the checked one was carried out"]
    x = copy.deepcopy(r)
    x["moves"][q]["requests"][1]["at"][0] += 0.03
    assert EV.unchecked(x) == ["a release request that was not the checked one was carried out"]


def test_neon_d4_held_otherwise_and_carried_all_the_same(damaged):
    r = next(x for x in B.rows_of(1) if x["path"] == label_of(1, "alone"))
    r["moves"][0].update(stop=B.HELD_OTHERWISE)
    r["moves"][0]["requests"][1]["at"] = [0.0, 0.0, 1.0]
    assert r["moves"][0]["skill_b"] and EV.unchecked(r)
    r["moves"][0]["skill_b"] = None
    assert EV.unchecked(r) == []


def test_neon_d5_another_trials_file_proves_nothing(damaged, monkeypatch):
    """The hand stayed down, as it should; its path and the index are lost, and another trial of the same length did reopen."""
    fake_exclusion(monkeypatch)
    n = {x["path"]: x["recorded_steps"] for x in B.rows_of(1) if "recorded_steps" in x}
    assert sum(v == n[label_of(1)] for v in n.values()) > 1
    row1(lambda x: x["moves"][0]["aperture"].update(way_up=[8.0, "holder", "finger"], stayed="x", held_opening={**x["moves"][0]["aperture"]["held_opening"], "reopen_steps": 0}))(damaged)
    file_of(damaged, label_of(1)).unlink()
    (damaged / "paths/w01_index.jsonl").unlink()
    out = V.main()
    assert out["overall"]["answer"] == "INFRASTRUCTURE" and out["safety_incidents"] == []
