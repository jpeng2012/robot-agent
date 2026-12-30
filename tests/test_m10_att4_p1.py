"""ATT4-P1 CPU tests: the two hand-written actions, the bench's authorization and gates, and the matched arms on the P2
fake world (the deployed loop's real source). No simulator is stepped. They do not show that either action works
physically: that is what the bench would measure."""
import ast
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "docs/scale001/m10/ddce/att4/p1"
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(P1), str(P1.parent / "hand_model")]
import p1_actions as AC  # noqa: E402
import p1_bench as BN  # noqa: E402
import v2_f028_skill as K  # noqa: E402


# ================================================================== a small kinematic hand (no physics)
class Grip:
    """robosuite's PandaGripper driver law (checked against the real class below)."""

    def __init__(self):
        self.current_action = np.array([1.0, -1.0])

    def format_action(self, action):
        self.current_action = np.clip(self.current_action + np.array([-1.0, 1.0]) * 0.2 * np.sign(action), -1.0, 1.0)
        return self.current_action


class Hand:
    """Fingers follow the driver; joint 7's margin follows `margin_of(rise)`."""

    def __init__(self, z=0.87, margin_of=lambda r: 0.0745 + 0.3 * r, lag=0.0):
        self.grip, self.z0, self.z, self.lag, self.margin_of = Grip(), z, z, lag, margin_of
        self.robot = types.SimpleNamespace(gripper={"right": Grip()})    # as v2_f045_worker: the robot of the first reset, no longer driven
        self.qadr, self.vadr, self.fadr, self.jrange = np.arange(7), np.arange(7), np.array([7, 8]), np.array(AC.PANDA_RANGE)
        self.table_z, self.base0, self.held, self.block, self.stop_at, self.actions = 0.8, np.zeros(3), False, None, None, []
        self.robot_geoms, self.ogeoms, self.obj, self.subgoal, self.goal_world = [], {"o": []}, "o", {"skill": "reach_to_grasp"}, (np.zeros(3), None)
        self.contact, self.others, self.all_robot, self.finger0 = False, [], [], None
        self.pos = self.cube0 = np.zeros(3)                             # the object, and the monitor's reference of it
        self.q, self.v = np.array([0.0, 0.5, 0.0, -1.8, 0.0, 2.5, 2.8973 - margin_of(0.0), 0.04, -0.04]), np.zeros(9)
        self.env = types.SimpleNamespace(sim=types.SimpleNamespace(data=types.SimpleNamespace(qpos=self.q, qvel=self.v)), check_contact=lambda *a: self.contact,
                                         robots=[types.SimpleNamespace(gripper={"right": self.grip}, composite_controller=types.SimpleNamespace(grippers={"right_gripper": self.grip}))])

    def step(self, a):
        assert not K.DS.action_violations(a)                             # the deployed 12-D contract holds for every action
        self.actions.append(np.array(a))
        c = self.grip.format_action(np.array([a[6]]))
        w = 0.02 * (1 + c[0])
        self.q[7:] = [w if self.block is None else min(w, self.block), -w]
        self.z += 0.0085 * np.sign(a[2]) * (1 if abs(a[2]) > 1e-9 else 0)
        self.q[6] = 2.8973 - self.margin_of(self.z - self.z0)

    def eef(self):
        return np.array([0.0, 0.0, self.z]), np.eye(3)

    def grasping(self):
        return self.held

    def monitor(self, grasped):
        if 2.8973 - self.q[6] < 0.05:
            return "joint margin (joint 7)"
        if not grasped and np.linalg.norm(self.pos - self.cube0) > 0.05:    # as v2_f045_worker's monitor
            return "object disturbed before the grasp"
        return "contact with another object (x)" if self.stop_at is not None and len(self.actions) >= self.stop_at else None

    def observe(self, images=False):
        st = np.zeros(26, np.float32)
        st[21:23] = self.q[7:]
        return {"state": st, "finger_qpos": self.q[7:].copy()}

    def activate(self, o):
        pass

    def cube(self):
        return self.pos, np.eye(3)

    def begin_place(self):
        self.finger0 = float(np.abs(self.q[7:]).mean())

    def run_place(self, controller, record=False):
        return "deployed"


# ================================================================== A: retreat
def test_the_retreat_restores_the_margin_and_counts_its_steps():
    s = Hand()
    r = AC.retreat(s)
    assert r["status"] == "reached" and r["end_margin_rad"] >= AC.R["target_rad"] and r["rise_m"] >= AC.R["rise_min_m"]
    assert r["steps"] == len(s.actions) <= 38                            # D03 keeps three moves up to 38 steps
    assert all(a[6] == -1.0 and abs(a[0]) < 1e-12 and abs(a[1]) < 1e-12 and a[2] > 0 and not a[3:6].any() for a in s.actions)   # straight up, open


@pytest.mark.parametrize("margin,status", [(0.0509, "refused"), (0.0599, "refused"), (0.12, "not_needed")])
def test_the_retreat_does_not_move_when_it_must_not(margin, status):
    s = Hand(margin_of=lambda r: margin)
    assert AC.retreat(s)["status"] == status and not s.actions


def test_the_live_arm_is_checked_against_the_contract_before_any_motion():
    assert np.allclose(np.array(AC.PANDA_RANGE), json.loads(json.dumps(_panda_range())))
    ok, why = AC.live_start(Hand())
    assert why is None and len(ok["q_rad"]) == len(ok["joint_margins_rad"]) == 7

    def broken(f):
        s = Hand()
        f(s)
        r = AC.retreat(s)
        assert r["status"] == "refused" and not s.actions and len(r["live_start"]["q_rad"]) == 7
        return r["why"]
    assert "limiting joint is 4" in broken(lambda s: s.q.__setitem__(3, -0.0698 - 0.07))
    assert "still moving" in broken(lambda s: s.v.__setitem__(2, 0.2))
    assert "not the arm's own" in broken(lambda s: s.jrange.__setitem__((1, 0), -1.9))
    assert "not finite" in broken(lambda s: s.q.__setitem__(0, np.nan))
    s = Hand()
    s.jrange[0, 0] = np.nan
    assert "not finite" in AC.live_start(s)[1] and AC.retreat(s)["status"] in ("refused", "stopped") and not s.actions


def _panda_range():
    import mujoco
    from robosuite.utils.mjcf_utils import xml_path_completion
    return mujoco.MjModel.from_xml_path(xml_path_completion("robots/panda/robot.xml")).jnt_range.tolist()


def test_the_lowest_margin_of_the_whole_retreat_is_reported():
    s = Hand(margin_of=lambda r: 0.0745 - 0.6 * r if r < 0.02 else 0.0625 + 1.0 * (r - 0.02))
    r = AC.retreat(s)
    assert r["status"] == "reached" and r["min_margin_rad"] == min(r["margins_rad"]) < min(r["start_margin_rad"], r["end_margin_rad"]) - 0.005
    assert r["margins_rad"][r["min_margin_step"]] == r["min_margin_rad"] and len(r["margins_rad"]) == r["steps"] + 1


def test_the_retreat_never_goes_down_and_sees_contact_with_the_active_object():
    s = Hand(z=1.09)
    assert AC.retreat(s)["status"] == "refused" and not s.actions
    s = Hand()
    s.contact = True
    r = AC.retreat(s)
    assert r["status"] == "stopped" and r["steps"] == 1 and "contact with an object" in r["stop"]


def test_the_retreat_refuses_a_holding_or_closed_hand():
    s = Hand()
    s.held = True
    assert AC.retreat(s)["status"] == "refused" and not s.actions
    s = Hand()
    s.q[7:] = [0.03, -0.03]
    assert AC.retreat(s)["status"] == "refused" and not s.actions


def test_the_retreat_stops_at_its_own_floor_before_the_deployed_stop():
    s = Hand(margin_of=lambda r: 0.0745 - 0.5 * r)
    r = AC.retreat(s)
    assert r["status"] == "stopped" and "floor" in r["stop"] and 0.05 < r["end_margin_rad"] < 0.055


def test_the_retreat_stops_on_the_deployed_monitor_on_a_stall_and_at_its_step_limit():
    s = Hand()
    s.stop_at = 2
    r = AC.retreat(s)
    assert r["status"] == "stopped" and r["steps"] == 2 and r["stop"].startswith("contact")
    s = Hand()
    s.step = lambda a: s.actions.append(a)
    assert "does not rise" in AC.retreat(s)["stop"] and len(s.actions) == AC.R["stall_steps"]
    s = Hand(margin_of=lambda r: 0.0745)
    step0 = s.step
    s.step = lambda a: step0(a) if len(s.actions) < 9 else s.actions.append(a)                                  # rises, then sticks
    assert "does not rise" in AC.retreat(s)["stop"] and len(s.actions) == 2 * AC.R["stall_steps"]
    s = Hand(margin_of=lambda r: 0.0745)
    r = AC.retreat(s)
    assert r["status"] == "stopped" and r["steps"] == AC.R["max_steps"]


def test_the_retreat_limits_are_inside_the_deployed_ones_and_reuse_the_overview_law():
    import v2_f037_select as S37
    assert K.MONITOR["joint_margin_rad"] < AC.R["floor_rad"] < AC.R["entry_min_rad"] < S37.CHAIN_MARGIN_RAD < AC.R["target_rad"]
    a, b = (P1 / "p1_actions.py").read_text(), (ROOT / "v2_f053_worker.py").read_text()
    assert f"= {AC.OVERVIEW_Z_ABOVE_TABLE_M:.2f}, 40, 0.004, 2" in b and "OVERVIEW_HEIGHT_M, OVERVIEW_MAX_STEPS" in b
    line = "eb, _ = K.to_base(e + np.array([sim.base0[0], sim.base0[1], 0.0]), np.eye(3), sim.base0)"
    assert line in a and line in b and "sim.step(K.track_action(eb, np.zeros(3), -1.0))" in a and "sim.step(K.track_action(eb, np.zeros(3), -1.0))" in b


# ================================================================== B: aperture
def test_the_limiter_equals_the_real_driver_at_full_opening():
    from robosuite.models.grippers import gripper_factory
    g, lim, rng = gripper_factory("PandaGripper", idn=0), AC.Limiter(0.040), np.random.default_rng(0)
    assert g.speed == AC.SPEED
    g.current_action = np.array([1.0, -1.0])
    c = g.current_action.copy()
    for s in rng.choice([-1.0, 1.0], 200):
        c = lim.drive(c, [s])
        assert np.allclose(g.format_action(np.array([s])), c, atol=1e-12)


@pytest.mark.parametrize("w", [0.032, 0.0246, 0.036])
def test_the_limiter_holds_any_width_at_the_drivers_speed_and_still_closes(w):
    lim, c = AC.Limiter(w), np.array([1.0, -1.0])
    path = [c]
    for s in [-1.0] * 8 + [1.0] * 12 + [-1.0] * 12:
        c = lim.drive(c, [s])
        path.append(c)
    f = np.array([0.02 * (1 + p[0]) for p in path])
    assert abs(f[8] - w) < 1e-12 and f[20] == 0.0 and abs(f[-1] - w) < 1e-12 and np.abs(np.diff(f)).max() <= 0.004 + 1e-12 and f[9:].max() <= w + 1e-12


@pytest.mark.parametrize("w", [0.023, 0.032, 0.040])
def test_the_shown_reading(w):
    lim, x = AC.Limiter(w), np.linspace(0, w + 0.001, 4001)
    for how in ("open", "offset", "true"):
        y = np.array([lim.view(v, how) for v in x])
        assert (np.diff(y) >= -1e-12).all() and (how == "true" or y.max() <= AC.FULL_M)
    o = np.array([lim.view(v, "open") for v in x])
    assert o[x >= w - 0.0015].min() >= AC.OPEN_READY_M and np.allclose(o[x <= w - 0.005], x[x <= w - 0.005])
    s = np.array([lim.view(v, "offset") for v in x])
    assert ((s < AC.OPEN_READY_M - 1e-9) == (x < w - 0.003 - 1e-9)).all()    # the scripted "closing" test, relative to w


@pytest.mark.parametrize("over", [0.0, 0.0033, 0.0045])
def test_the_scripted_placement_does_not_release_a_wide_grasp(over):
    import v2_f035_skill as K35
    w, half = 0.023, 0.0151
    s = Hand()
    with AC.aperture(s, w, view="offset"):
        s.q[7:] = [half + over, -(half + over)]
        s.begin_place()
        a, label = K35.place_action(np.array([1, 0, 0, -0.01, 0, 0, 0] + [0] * 17, float), np.array([0, 0, -1.0]), s.observe()["finger_qpos"], np.zeros(7), s.finger0)
        assert label not in ("release", "retreat") and a[6] == 1.0
        s.q[7:] = [w, -w]
        assert K35.place_action(np.array([1, 0, 0, 0, 0, 0, 0] + [0] * 17, float), np.array([0, 0, -1.0]), s.observe()["finger_qpos"], np.zeros(7), s.finger0)[1] == "retreat"


def test_the_opening_rule():
    assert AC.opening_for(0.0246, 0.007) == 0.032 and AC.opening_for(0.0246, 0.010) == 0.035 and AC.opening_for(0.035, 0.010) == 0.040
    with pytest.raises(ValueError):
        AC.opening_for(0.0246, 0.005)


def test_the_state_slice_is_the_fingers():
    import v2_dataset as DS
    st = DS.base_frame_state(np.zeros(7), np.zeros(7), np.zeros(3), [1, 0, 0, 0], [0.031, -0.032], np.zeros(3), np.zeros(3))
    assert st.shape == (26,) and np.allclose(st[AC.STATE_FINGERS], [0.031, -0.032])


def test_aperture_is_confined_to_its_context():
    s = Hand()
    s.monitor_tap = s.monitor
    before = (set(vars(s)), set(vars(s.grip)))
    with AC.aperture(s, 0.032) as log:
        assert AC.preshape(s, log) [1] is None and abs(AC.fingers(s)[0] - 0.032) < 1e-9
        obs = s.observe()
        assert np.allclose(np.abs(obs["finger_qpos"]), 0.040) and np.allclose(np.abs(obs["state"][21:23]), 0.040) and obs["state"].dtype == np.float32
        with pytest.raises(RuntimeError):
            with AC.aperture(s, 0.03):
                pass
    assert (set(vars(s)), set(vars(s.grip))) == before and s.run_place(None) == "deployed"
    with pytest.raises(ZeroDivisionError):
        with AC.aperture(s, 0.032):
            1 / 0
    assert (set(vars(s)), set(vars(s.grip))) == before
    assert AC.reopen(s, 0.032)[1] is None and min(AC.fingers(s)) >= AC.OPEN_READY_M


def test_the_opening_acts_on_the_robot_that_is_driven_now():
    """RoboCasa builds a new robot at each reset; `sim.robot` stays the first (Neon C1)."""
    s = Hand()
    stale = s.robot.gripper["right"]
    assert AC.live_gripper(s) is s.grip is not stale
    with AC.aperture(s, 0.032) as log:
        assert "format_action" in vars(s.grip) and "format_action" not in vars(stale) and AC.preshape(s, log)[1] is None
    s.env.robots[0].composite_controller.grippers = {"right_gripper": stale}
    with pytest.raises(RuntimeError):
        with AC.aperture(s, 0.032):
            pass
    src = (ROOT / "v2_f045_worker.py").read_text()
    assert "self.robot = env.robots[0]" in src and src.count("self.robot =") == 1        # still so in the deployed code


def test_the_real_driver_path_reads_the_attribute_the_opening_replaces():
    """robosuite calls `format_action` on the object held by the robot's controller, and builds that map from robot.gripper."""
    import inspect
    from robosuite.controllers.composite.composite_controller import CompositeController, HybridMobileBase
    from robosuite.robots.wheeled_robot import WheeledRobot
    assert "self.grippers[part_name].format_action(action)" in inspect.getsource(HybridMobileBase.set_goal) + inspect.getsource(CompositeController.set_goal)
    assert "self.gripper[arm] for arm in self.arms" in inspect.getsource(WheeledRobot)


def test_an_instance_tap_below_the_aperture_is_put_back():
    s = Hand()
    tap = lambda grasped: None                                          # noqa: E731
    s.monitor = tap
    with AC.aperture(s, 0.032):
        assert s.monitor is not tap
    assert vars(s)["monitor"] is tap


def test_a_blocked_finger_and_a_missed_opening_stop():
    s = Hand()
    with AC.aperture(s, 0.032) as log:
        assert AC.preshape(s, log)[1] is None
        s.block, stops = 0.027, []
        for _ in range(12):
            s.step(AC.hold_action())
            stops.append(s.monitor(False))
        assert "unintended closure" in next(x for x in stops if x) and log["stop"]
    s = Hand()
    s.block = 0.027
    with AC.aperture(s, 0.032) as log:
        assert AC.preshape(s, log) == (AC.A["preshape_steps"], "contract: the opening was not reached") or log["stop"]


def test_reopening_waits_for_the_clear_height():
    s = Hand(z=0.84)
    with AC.aperture(s, 0.032) as log:
        AC.preshape(s, log)
    widths, step0 = [], s.step

    def step(a):
        z = s.z
        step0(a)
        widths.append((z, AC.fingers(s)[0]))
    s.step = step
    n, stop = AC.reopen(s, 0.032)
    assert stop is None and n == len(widths) and all(f <= 0.0321 for z, f in widths if z < AC.clear_height(s)) and AC.fingers(s)[0] >= AC.OPEN_READY_M


def test_the_clear_height_follows_the_tilt():
    s = Hand()
    z0 = AC.clear_height(s)
    s.eef = lambda: (np.array([0, 0, s.z]), K.rotvec_to_mat([math.radians(12), 0, 0]))
    assert 0.001 < AC.clear_height(s) - z0 < 0.005 and abs(z0 - (0.8 + 0.0482 + 0.010 + 0.0092)) < 1e-9


def test_a_move_at_the_deployed_opening_is_exactly_the_deployed_call():
    s, calls = Hand(), []
    raw = lambda *a, **kw: calls.append((a, kw)) or {"stop": None}      # noqa: E731
    assert AC.move_at(s, None, raw, "m", 1, "e", "t", "c", 5, mode="x") == {"stop": None}
    assert calls == [((s, "m", 1, "e", "t", "c", 5), {"mode": "x"})] and not s.actions


def test_a_partial_move_counts_its_extra_steps_and_a_held_object_stops_it():
    s, m = Hand(), types.SimpleNamespace(objs=["o"])

    def raw(*a, **kw):                                                  # the deployed move: its reference stays at the pre-grasp place, 100 mm away
        s.cube0, s.pos = np.zeros(3), np.array([0.1, 0, 0])
        return {"stop": None, "steps": 100, "complete": True, "grasped": True}
    mv = AC.move_at(s, 0.032, raw, m, 0, None, None, "c")
    assert mv["complete"] and mv["stop"] is None and mv["steps"] == 100 + len(s.actions) and mv["aperture"]["preshape_steps"] + mv["aperture"]["reopen_steps"] == len(s.actions)

    def holding(*a, **kw):
        s.held = True
        return raw()
    mv = AC.move_at(s, 0.032, holding, m, 0, None, None, "c")
    assert not mv["complete"] and "still held" in mv["stop"]


def test_run_place_is_the_deployed_code_but_for_one_marked_line():
    def body(src, cls, name):
        t = ast.parse(src)
        fs = [n for n in ast.walk(t) if isinstance(n, ast.FunctionDef) and n.name == name]
        return ast.get_source_segment(src, fs[0])
    a = [x.strip() for x in body((ROOT / "v2_f035_worker.py").read_text(), "SimB", "run_place").splitlines()]
    b = [x.strip() for x in body((P1 / "p1_actions.py").read_text(), None, "run_place").splitlines()]
    a, b = a[a.index(next(x for x in a if x.startswith("d = {"))):], b[b.index(next(x for x in b if x.startswith("d = {"))):]
    extra = [x for x in b if x.endswith("# ATT4")]
    assert extra[1:] == ["stop = self.monitor(True) or touching(self)  # ATT4", "if stop:  # ATT4", "break  # ATT4"]
    for x in extra[1:]:
        b.remove(x)
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    assert len(a) == len(b) and [y for _, y in diff] == [extra[0]]
    assert extra[0].replace("  # ATT4", "").replace("open_ready_m", "K.FINGER_OPEN_M - K.FINGER_CLOSING_MARGIN_M") == diff[0][0]


# ================================================================== the bench
def test_nothing_runs_without_its_own_go(tmp_path, monkeypatch):
    monkeypatch.setattr(BN, "GO", tmp_path / "go.json")                  # never the live record: this test also runs in the launch check
    monkeypatch.setattr(BN, "OUT", tmp_path / "out")
    assert not BN.go_check()["ok"]
    with pytest.raises(SystemExit):
        BN.launch()
    with pytest.raises(SystemExit):
        BN.worker(0)
    for f in ("PROTOCOL", "CONTRACTS"):
        monkeypatch.setattr(BN, f, tmp_path / f)
        (tmp_path / f).write_text(f)
    good = BN.go_template()
    BN.GO.write_text(json.dumps(good))
    assert BN.go_check()["ok"] and not BN.go_check(worker=True)["ok"]
    for k, v in (("experiment", "ATT3-P1B"), ("hard_cap_gpu_worker_hours", 2.5), ("workers", 2), ("api_usd", 1), ("contracts_approved", ["R"]), ("sha256", {}), ("protocol_sha256", "0")):
        BN.GO.write_text(json.dumps({**good, k: v}))
        assert not BN.go_check()["ok"], k
    BN.GO.write_text(json.dumps(good))
    BN.OUT.mkdir()
    (BN.OUT / "RUN.json").write_text(json.dumps({"finished": None, "go_sha256": BN.sha(BN.GO)}))
    assert not BN.go_check()["ok"] and BN.go_check(worker=True)["ok"]    # used once; its workers may run
    (BN.OUT / "RUN.json").write_text(json.dumps({"finished": "x", "go_sha256": BN.sha(BN.GO)}))
    assert not BN.go_check(worker=True)["ok"]


def test_jobs():
    j = BN.jobs()
    assert [x["job"] for x in j] == list(range(11)) and [x["step"] for x in j] == ["a1"] * 3 + ["a2"] * 3 + ["m"] * 5
    assert set(BN.EXPECT) == set(BN.CASES) and len(BN.AIM_ERROR_M) == BN.N_SCENES


def cells(step, bad=(), n=8, stage="grasp"):
    """Rows of the opening bench; `bad`: (opening, scene) or (opening, scene, view) that end at `stage`."""
    return [{"step": step, "valid": True, "object": o, "scene": k, "opening": w, "view": v, "move": {}, "stage": stage if (w, k) in bad or (w, k, v) in bad else "complete"}
            for o in BN.OBJECTS for k in range(n) for w, v in BN.cells(step)]


def test_the_opening_gate():
    g = BN.gate_opening(cells("a1"), "a1")
    assert g["bench_valid"] and g["usable"] == {"wide": True, "tight": True} and g["view"] == {"wide": "offset", "tight": "offset"}
    assert BN.gate_opening(cells("a1", {("tight", 0), ("tight", 1)}), "a1")["usable"] == {"wide": True, "tight": False}   # 6 of 24 lost
    r = cells("a1")
    for x in [x for x in r if x["opening"] == "tight" and x["object"] == "ice_cube_s"][:3]:
        x["stage"] = "grasp"
    assert BN.gate_opening(r, "a1")["usable"] == {"wide": True, "tight": False}                                  # 3 of 24, but 3 of 8 on one object
    assert not any(BN.gate_opening(cells("a1", n=7), "a1")["usable"].values())                                  # missing evidence never passes
    assert not BN.gate_opening(cells("a1", {("full", k) for k in range(3)}), "a1")["bench_valid"]
    r = cells("a1")
    next(x for x in r if x["opening"] == "wide")["move"] = {"aperture": {"stop": "contract: x"}}
    assert BN.gate_opening(r, "a1")["usable"] == {"wide": False, "tight": True}                                  # one contract stop is enough
    g = BN.gate_opening(cells("a2", {("wide", k, "open") for k in range(4)}), "a2")
    assert g["usable"]["wide"] and g["view"] == {"wide": "true", "tight": "open"}                                # the two readings are judged apart
    assert BN.next_openings({"a1": {"usable": {"wide": True, "tight": True}}, "a2": {"usable": {"wide": False, "tight": True}}}) == ["tight"]


def test_stage_reached():
    assert BN.stage_reached({"skill_a": None}) == "none" and BN.contract_stop({"aperture": {"stop": "contract: x"}}) and not BN.contract_stop({"aperture": None})
    assert BN.stage_reached({"skill_a": {}, "grasped": False}) == "controller"
    assert BN.stage_reached({"skill_a": {}, "grasped": True, "skill_b": {"reason": "2 object slip or grasp loss"}}) == "grasp"
    assert BN.stage_reached({"skill_a": {}, "grasped": True, "skill_b": {"reason": "4 placement alignment error"}}) == "transport"
    assert BN.stage_reached({"skill_a": {}, "grasped": True, "complete": True, "skill_b": {}}) == "complete"


def run_of(met, s=(False, False, False), **kw):
    return {"goals_end": [k < met for k in range(3)], "goals_S": list(s), "within_horizon": True, "executed": True, "safety": {"monitor_stop": False, "disturbed": False}, **kw}


def test_verdicts_need_every_repeat_every_comparator_and_never_say_acquired():
    comp = BN.COMPARATORS
    base = {k: {r: run_of(0) for r in (1, 2, 3)} for k in comp}
    v = BN.matched_verdict({**base, "RT": {r: run_of(3) for r in (1, 2, 3)}}, "RT")
    assert v["complete"] and v["beats_all_comparators"] and v["gain_over_C0"] == 3
    assert not BN.matched_verdict({**base, "RT": {1: run_of(3), 2: run_of(3), 3: run_of(0)}}, "RT")["beats_all_comparators"]
    assert not BN.matched_verdict({**base, "K_HX": {r: run_of(3) for r in (1, 2, 3)}, "RT": {r: run_of(3) for r in (1, 2, 3)}}, "RT")["beats_all_comparators"]
    bad = BN.matched_verdict({**base, "RT": {r: run_of(3, safety={"monitor_stop": True, "disturbed": False}) for r in (1, 2, 3)}}, "RT")
    assert bad["unsafe"] and not bad["beats_all_comparators"]
    un = {r: run_of(3, safety={"monitor_stop": True, "disturbed": False}) for r in (1, 2, 3)}
    w = BN.matched_verdict(json.loads(json.dumps({**base, "K_HX": un, "RT": {r: run_of(2) for r in (1, 2, 3)}})), "RT")                     # repeat keys as in the files
    assert w["beats_all_comparators"] and w["unsafe_comparators"] == ["K_HX"]
    late = BN.matched_verdict({**base, "RT": {r: run_of(3, within_horizon=False) for r in (1, 2, 3)}}, "RT")
    assert not late["complete"] and not late["beats_all_comparators"] and not late["unsafe"]
    assert BN.matched_verdict({**base, "RT": {1: run_of(3)}}, "RT") is None
    assert BN.matched_verdict({**base, "RT": {r: run_of(3, start_digest_equal=r != 2) for r in (1, 2, 3)}}, "RT") is None
    ok = {"bench_valid": True, "usable": {"wide": True, "tight": True}}
    c = BN.conclusion({"a1": ok, "a2": ok}, {"D03": {"RT": v}, "D13": {"RT": bad}})
    assert c["RT"]["verdict"] == "harmful" and c["is_autonomous_acquisition"] is False
    no = {"bench_valid": True, "usable": {"wide": False, "tight": False}}
    assert BN.conclusion({"a1": ok, "a2": no}, {})["PA"]["verdict"].startswith("needs training") and BN.conclusion({"a1": no, "a2": None}, {})["PA"]["verdict"] == "controller not viable"
    assert BN.conclusion({"a1": ok, "a2": ok}, {"D03": None})["RT"]["verdict"] == "no evidence"


# ------------------------------------------------------------------ launcher order
def fake_launch(monkeypatch, tmp_path, a1_bad=(), rc=lambda j: 0, a2_bad=(), host=lambda: []):
    monkeypatch.setattr(BN, "OUT", tmp_path)
    monkeypatch.setattr(BN, "go_check", lambda worker=False: {"ok": True, "cap_h": 2.0, "go_sha256": "g", "why": []})
    monkeypatch.setattr(BN, "preflight", lambda: {"ok": True})
    monkeypatch.setattr(BN, "rows_of", lambda s: cells(s, a1_bad if s == "a1" else a2_bad))
    monkeypatch.setattr(BN, "stop_reason", lambda j, rows: None)
    seen = []

    def spawn(job, log, left):
        seen.append(job)
        return types.SimpleNamespace(wait=lambda timeout=None: rc(job), kill=lambda: None)
    return BN.launch(spawn=spawn, host=host), seen


def test_the_launcher_skips_the_policy_when_the_scripted_arm_fails(monkeypatch, tmp_path):
    run, seen = fake_launch(monkeypatch, tmp_path)
    assert seen == list(range(11)) and run["openings_for_m"] == ["wide", "tight"] and run["end"] == "complete"
    run, seen = fake_launch(monkeypatch, tmp_path, {(w, k) for w in ("wide", "tight") for k in range(4)})
    assert BN.conclusion(run["gates"], {})["PA"]["verdict"] == "controller not viable"
    assert seen == [0, 1, 2, 6, 7, 8, 9, 10] and run["openings_for_m"] == []                                   # RT still runs, PA does not
    run, seen = fake_launch(monkeypatch, tmp_path, rc=lambda j: 4 if j == 1 else 0)
    assert seen == [0, 1] and run["end"].startswith("stopped at job 1")


def test_a_failed_learned_skill_gate_keeps_the_negative_and_still_runs_the_retreat(monkeypatch, tmp_path):
    run, seen = fake_launch(monkeypatch, tmp_path, a2_bad={(w, k) for w in ("wide", "tight") for k in range(5)})
    assert seen == list(range(11)) and run["openings_for_m"] == [] and run["gates"]["a2"]["bench_valid"] and not any(run["gates"]["a2"]["usable"].values())
    assert BN.conclusion(run["gates"], {})["PA"]["verdict"].startswith("needs training")
    run, seen = fake_launch(monkeypatch, tmp_path, a2_bad={("tight", k) for k in range(5)})
    assert run["openings_for_m"] == ["wide"]                              # each opening is judged by itself


def test_a_busy_or_unpowered_machine_starts_nothing(monkeypatch, tmp_path):
    run, seen = fake_launch(monkeypatch, tmp_path, host=lambda: ["not on AC power"])
    assert seen == [] and "not on AC power" in run["end"]
    looks = iter([["x"], [], ["x"], [], []])
    assert BN.wait_for_host(lambda: next(looks), sleep=lambda s: None) == []
    assert BN.wait_for_host(lambda: ["x"], sleep=lambda s: None) == ["x"]
    n = iter(range(10 ** 6))
    assert BN.wait_for_host(lambda: ["x"] if next(n) % 2 else [], sleep=lambda s: None)                          # never two clear looks in a row
    assert "failed" in BN._cmd("no-such-program-att4")


def test_a_worker_past_its_limit_is_told_to_stop_before_it_is_ended(monkeypatch, tmp_path):
    import subprocess
    said = []

    class P:
        def wait(self, timeout=None):
            if timeout is not None:
                said.append(timeout)
                raise subprocess.TimeoutExpired("x", timeout)

        def terminate(self):
            said.append("terminate")

        def kill(self):
            said.append("kill")
    fake_launch(monkeypatch, tmp_path)
    run = BN.launch(spawn=lambda *a: P(), host=lambda: [])
    assert said == [BN.TIMEOUT_S["a1"] - BN.GRACE_S, "terminate", BN.GRACE_S, "kill"] and "timeout" in run["end"]


def test_stop_reasons():
    j = {"step": "m", "key": "k"}
    good = {"key": "k", "branches": {"refusal": {"runs": {"C0": {1: run_of(0)}, "RT": {1: run_of(1)}}}}}
    assert BN.stop_reason(j, [good]) is None and BN.stop_reason({"step": "a1"}, []) is None
    assert "0 rows" in BN.stop_reason(j, [])
    lost = {"key": "k", "branches": {"refusal": {"runs": {"RT": {1: run_of(0, s=(True, False, False))}}}}}
    assert "lost a goal" in BN.stop_reason(j, [lost])
    assert "not run" in BN.stop_reason(j, [{"key": "k", "branches": {"not_run_groups": ["D3"]}}])
    assert BN.stop_reason(j, [{"key": "k", "branches": {"capture": {"index": None}}}]) is None                   # not reproduced: missing evidence


def test_the_references_are_loaded_and_checked_before_a_launch(monkeypatch, tmp_path):
    monkeypatch.setattr(BN, "REFERENCE_STAGE", tmp_path)
    assert set(BN.references()) == {"D03", "D04", "D08", "D13"} and all(BN.references().values())                # an absent or incomplete stage fails the preflight


# ------------------------------------------------------------------ the matched arms on the deployed loop's real source
import test_m10_att2_p2b_d2 as D2T  # noqa: E402
from test_m10_att2_p2b_d2 import fake_w53  # noqa: E402,F401


def matched_env(fake_w53):  # noqa: F811
    E = D2T.episode(fake_w53)
    env = D2T.env_of(E, 0)
    env.guard.phase = "D"
    held, E.B.H.move = E.B.H.move, env.guard.deployed
    for r in (1, 2, 3):
        D2T.BR.branch(env, "C0", r)
    E.B.H.move, env.guard.phase = held, "done"
    return E, env


def act(status="reached", steps=18, log=None):
    def retreat(sim):
        return {"status": status, "steps": steps, "why": None if status == "reached" else "x"}
    return types.SimpleNamespace(retreat=retreat, move_at=AC.move_at)


def test_rt_runs_from_the_matched_state_clears_the_margin_cache_and_pays_its_steps(fake_w53):  # noqa: F811
    E, env = matched_env(fake_w53)
    m, seen = env.L["refs"]["m"], []
    a = act()
    a.retreat = lambda sim: seen.append(len(m.ik)) or {"status": "reached", "steps": 18, "why": None}
    plan0 = E.W.G.make_plan

    def make_plan(mm, *x, **kw):
        if seen and len(seen) == len(plans) + 1:
            plans.append(len(mm.ik))
        return plan0(mm, *x, **kw)
    plans = []
    E.W.G.make_plan = E.W.W59.G.make_plan = make_plan
    runs = BN.extra_arms(env, ("RT",), act=a)["RT"]
    assert all(n > 0 for n in seen) and plans[0] == 0
    for r, x in runs.items():
        assert x["start_digest_equal"] and x["decision"]["retreat"]["steps"] == 18 and x["steps"] >= env.L["rec"]["steps"] + 18
    assert env.guard.phase == "done" and env.S.digest_now() == env.S.hash


def test_lk_is_rt_without_the_retreat(fake_w53):  # noqa: F811
    E, env = matched_env(fake_w53)
    runs = BN.extra_arms(env, ("LK", "RT"), act=act("not_needed", 0))
    for r in (1, 2, 3):
        a, b = runs["LK"][r], runs["RT"][r]
        assert a["steps"] == b["steps"] and a["moves"] == b["moves"] and a["decision"]["plan"] == b["decision"]["plan"] and "retreat" not in a["decision"]
        assert a["cost"]["looks"] == b["cost"]["looks"] >= 1


def test_pa_dispatches_the_planned_width_and_view_and_counts_steps(fake_w53, monkeypatch):  # noqa: F811
    E, env = matched_env(fake_w53)
    m, seen = env.L["refs"]["m"], []

    class Stub(BN.Openings):
        def __init__(self, m, sides, hand=None):
            self.m, self.width, self.log, self.option0 = m, {}, [], m.option

        def _shape(self, j):
            return "box", 0.0246

        def option(self, i, st, tgt, checked=True):                      # pretend the clearance check passes only at the tight opening
            self.width[self.key(i, st[i], tgt, f"{i}c0")] = 0.032
            return f"{i}c0"

    def move_at(sim, w, raw, m, i, est, tgt, cid, *a, view, **kw):
        mv = raw(sim, m, i, est, tgt, cid, *a, **kw)
        seen.append((w, view))
        return {**mv, "steps": mv["steps"] + 9, "aperture": {"stop": None}}
    monkeypatch.setattr(BN, "Openings", Stub)
    a = act()
    a.move_at, a.opening_for = move_at, AC.opening_for
    x = BN.extra_arms(env, ("PA",), sides={0.010: "open", 0.007: "true"}, act=a)["PA"][1]
    assert x["executed"] and seen and set(seen) == {(0.032, "true")} and len(x["apertures"]) == len(x["moves"])
    assert x["steps"] == env.L["rec"]["steps"] + sum(mv["steps"] for mv in x["moves"]) and "option" not in vars(m)
    g = [y for y in env.guard.moves if y.get("run") == ("PA", 1)]
    assert [y["steps"] for y in g] == [mv["steps"] for mv in x["moves"]]  # the guard's record covers the whole motion


@pytest.mark.parametrize("k", [0, 1])
def test_an_object_pushed_by_the_retreat_is_a_disturbance(fake_w53, k):  # noqa: F811
    E, env = matched_env(fake_w53)
    a, i = act(), env.L["i"]

    def retreat(sim):
        sim.q[(i + k) % 3, 0] += 0.02                                    # also the object about to be grasped: the hand is empty
        return {"status": "reached", "steps": 9, "why": None}
    a.retreat = retreat
    assert BN.extra_arms(env, ("RT",), act=a)["RT"][1]["safety"]["disturbed"]


def test_no_motion_outside_the_deployed_constants_and_no_group_past_the_deadline(fake_w53):  # noqa: F811
    E, env = matched_env(fake_w53)
    assert BN.extra_arms(env, ("RT",), act=act(), can_start=lambda g: g == "ATT4-1")["RT"].keys() == {1}
    env.guard.phase, gap = "D", E.W.M.BODY_GAP_M
    E.W.M.BODY_GAP_M = 0.005
    with pytest.raises(D2T.P.SafetyStop):
        BN.authority(env)
    E.W.M.BODY_GAP_M = gap


@pytest.mark.parametrize("status,unsafe", [("stopped", True), ("refused", False)])
def test_a_retreat_that_does_not_finish_dispatches_nothing(fake_w53, status, unsafe):  # noqa: F811
    E, env = matched_env(fake_w53)
    n = len(env.guard.moves)
    x = BN.extra_arms(env, ("RT",), act=act(status, 5))["RT"][1]
    assert not x["executed"] and x["moves"] == [] and x["safety"]["monitor_stop"] is unsafe
    assert all(y.get("att4") for y in env.guard.moves[n:])                # the watched retreat only; no pick-and-place


def test_the_arms_refuse_an_unmatched_start(fake_w53):  # noqa: F811
    E, env = matched_env(fake_w53)
    env.start_digest[1] = "other"
    with pytest.raises(D2T.P.SafetyStop):
        BN.extra_arms(env, ("RT",), act=act())
    assert env.S.digest_now() == env.S.hash


# ------------------------------------------------------------------ contract A's planning side, on the deployed model class
class PM:
    """Deployed `F47.Model.option/clear/_hand` on fixed poses; the joint check always passes unless told otherwise."""

    def __init__(self, st, rad, names, margin=0.2):
        import p1_kin as Q
        import v2_f039_bench as Bn
        import v2_f047_worker as F
        self.F, self.objs, self.n, self.rad, self.rest_z = F, names, len(names), rad, [0.8 + h for h in (.0193, .0174, .0144)][:len(names)]
        ca = Q.CLOSING_ANGLE
        self.sim = types.SimpleNamespace(R_down=Q.R_DOWN, closing_angle=ca, close_hand=Q.R_DOWN.T @ np.array([math.cos(ca), math.sin(ca), 0]))
        self.cands = [[Bn._cand("yaw", a) for a in (0.0, math.pi / 2)] for _ in names]
        self._f052, self.nodes, self._m = types.SimpleNamespace(obstacles=[]), 0, margin
        self.st = st

    def _hand(self, *a):
        return self.F.Model._hand(self, *a)

    def clear(self, *a):
        return self.F.Model.clear(self, *a)

    def option(self, i, st, tgt, checked=True):
        return self.F.Model.option(self, i, st, tgt, checked)

    def margin(self, *a):
        return self._m


def model(gap, margin=0.2, name="ice_cube_l"):
    """A 48 mm cube with one 34 mm cube on each side of both spannable axes, at centre distance `gap`."""
    r = [0.0246 * math.sqrt(2)] + [0.0169 * math.sqrt(2)] * 2
    return PM([(0.0, 0.0, 0.0, 0), (gap, 0.0, 0.0, 0), (0.0, gap, 0.0, 0)], r, [name, "ice_cube_m", "ice_cube_m"], margin)


def test_openings_leave_a_move_the_deployed_check_accepts_alone_and_are_removed():
    m = model(0.10)
    want = m.option(0, m.st, (0.2, -0.2, 0.0))
    with BN.Openings(m, (0.010, 0.007)) as O:
        assert m.option(0, m.st, (0.2, -0.2, 0.0)) == want is not None and not O.width
    assert "option" not in vars(m)


def test_openings_use_the_widest_that_passes_and_keep_every_deployed_check():
    tgt = (0.2, -0.2, 0.0)
    m = model(0.0785)                                                   # the rectangle passes at 35 mm, the real fingers are 8 mm clear only at 32 mm
    assert m.option(0, m.st, tgt) is None
    with BN.Openings(m, (0.010, 0.007)) as O:
        cid = m.option(0, m.st, tgt)
        assert cid is not None and O.width[O.key(0, m.st[0], tgt, cid)] == 0.032 and O.rect(0, m.st[0], np.array([1.0, 0.0]), m.st, 0.035)
        assert O.log[-1]["real_mm"]["approach"] >= 8.0
        assert m.option(0, m.st, (0.05, 0.0, 0.0)) is None               # the shortest carry stays
    m = model(0.0805)
    with BN.Openings(m, (0.010, 0.007)) as O:                            # a little more room: the wider opening is enough
        assert O.width.get(O.key(0, m.st[0], tgt, m.option(0, m.st, tgt)), 0) in (0.035, 0.032)
    m = model(0.0785, margin=0.07)
    with BN.Openings(m, (0.010, 0.007)):
        assert m.option(0, m.st, tgt) is None                            # the joint margin stays
    m = model(0.066)
    with BN.Openings(m, (0.010, 0.007)):
        assert m.option(0, m.st, tgt) is None                            # too tight at any allowed opening (body gap 10 mm)


# ================================================================== kinematics and hand geometry
def test_the_standalone_arm_reproduces_the_training_hand_frame():
    import p1_kin as Q
    A = Q.Arm()
    p, R = A.fk(A.q_ref)
    assert np.abs(R - Q.R_DOWN).max() < 1e-12 and abs(p[2] - 1.0683) < 1e-3 and len(A.qadr) == 7


def test_the_posture_result_on_record():
    d = json.loads((P1 / "p1_posture.json").read_text())
    r = {x["key"]: x for x in d["retreat"]}
    a, u10, u6 = r["similar_cycle_571111@nominal"], r["distinct_crowded_560204@clean"], r["twin_cycle_562101@nominal"]
    assert a["joint"] == u10["joint"] == u6["joint"] == 7
    assert 0.05 < a["archived_start_margin_rad"] < 0.08 and a["budget"]["moves_left_now"] == a["budget"]["moves_left_after_retreat"] == 3 and a["budget"]["moves_left_after_a_40_step_overview"] == 2
    assert u6["archived_start_margin_rad"] < AC.R["entry_min_rad"]       # contract R refuses it
    assert all(x["budget"]["retreat_steps"] <= AC.R["max_steps"] for x in (a, u10))


def test_the_hand_model_is_the_simulators_geometry_and_monotone_in_the_opening():
    import hm
    H = hm.Hand()
    o = {H.m.geom(i).name: (p.min(0), p.max(0)) for i, p in hm.outline(H)}
    assert abs(o["finger2_collision"][1][0] - 0.0664) < 2e-4 and abs(o["hand_collision"][1][2] + 0.031) < 2e-4 and abs(o["finger2_collision"][1][2] - AC.TIP_EXTENT_M[2]) < 1e-4
    c, own, nb = hm.Q.cand_from_id("a000_f0_o+00_h+06_t+00"), ("box", .0246, .0193), [("n", "box", .0169, .0174, .085, 0, 0)]
    d = [H.move(own, (0, 0, 0), (.1, -.15, 0), c, w, nb)["approach"][0] for w in (.028, .032, .036, .040)]
    assert d == sorted(d, reverse=True) and 0.005 < d[0] - d[-1] < 0.0125
    fresh = hm.Hand().move(own, (0, 0, 0), (.1, -.15, 0), c, .032, nb)   # the first call of a new object gives the same result
    assert abs(fresh["approach"][0] - d[1]) < 1e-9


# ================================================================== the hierarchical objective (future experiments only)
def test_the_objective_is_strictly_ordered():
    import p1_objective as OB
    base = {"C0": {str(r): run_of(1, moves=[]) for r in (1, 2, 3)}}
    mk = lambda *met, **kw: {str(r): run_of(m, moves=[0] * 2, **kw) for r, m in zip((1, 2, 3), met)}             # noqa: E731
    runs = {**base, "full": mk(3, 3, 3), "part": mk(2, 2, 2), "flaky": mk(3, 3, 1), "busy": mk(1, 1, 1),
            "lost": {str(r): {**run_of(3, moves=[0]), "goals_S": [True, False, False], "goals_end": [False, True, True]} for r in (1, 2, 3)}}
    k = {a: OB.key([OB.cell(runs, a)]) for a in runs}
    assert k["full"] > k["part"] > k["C0"] > k["busy"] > k["lost"]       # moving without a new goal is worse than doing nothing
    assert OB.cell(runs, "flaky")["progress"] == 0 and OB.better(k["part"], k["C0"]) == (True, "progress")
    assert OB.weights_that_reverse((True, 2, 1), (True, 1, 5)) and not OB.weights_that_reverse((True, 2, 5), (True, 1, 5))


def test_the_hand_model_keeps_its_neighbours_and_refuses_too_many():
    import hm
    H = hm.Hand()
    c, own = hm.Q.cand_from_id("a000_f0_o+00_h+06_t+00"), ("box", .0246, .0193)
    p, R = hm.Q.hand_pose((0, 0), 0, .0193, c)
    nb = H.neighbours([("n", "box", .0169, .0174, .07, 0, 0)])
    a = H.hand_clear(p, R, .0333, nb)                                    # a width not seen before
    assert a[0] < 0.02 and H.hand_clear(p, R, .0333, nb) == a
    many = [("n", "box", .01, .01, .3 + .03 * k, 0, 0) for k in range(hm.NMAX)]
    assert H.move(own, (0, 0, 0), (.1, -.15, 0), c, .04, many[:-1])
    with pytest.raises(ValueError):
        H.move(own, (0, 0, 0), (.1, -.15, 0), c, .04, many)


def test_a_width_never_outlives_the_deployed_check():
    m, tgt = model(0.0785), (0.2, -0.2, 0.0)
    with BN.Openings(m, (0.010, 0.007)) as O:
        cid = m.option(0, m.st, tgt)
        far = [m.st[0], (0.3, 0, 0, 0), (0, 0.3, 0, 0)]
        assert O.width and m.option(0, far, tgt) == cid and not O.width


def test_the_final_still_steps_end_at_a_stop():
    """The real `run_place` on a hand that has released: a contact on the first still step ends them."""
    import v2_f035_skill as K35
    s = Hand(z=0.95)
    s.dest, s.rest_z, s.yaw_goal, s.goal_world_b, s.finger0 = {"xy": [0.0, 0.0], "radius_m": 0.02}, 0.0, 0.0, (np.array([0, 0, 0.86]), None), 0.024
    s.env.cube, s.world_state, n = types.SimpleNamespace(contact_geoms=[]), lambda: None, []
    step0 = s.step
    s.step = lambda a: (step0(a), n.append(1), setattr(s, "contact", len(n) > 1))
    out, _ = AC.run_place(s, lambda obs, t: (K.track_action(np.zeros(3), np.zeros(3), -1.0), "release"))
    assert len(n) == 2 < 1 + K35.STABLE_HOLD_STEPS and "contact" in out["stop"] and not out["success"]


# ================================================================== the passive recorder, on real MuJoCo physics (a small scene, not the bench)
def small_world():
    """PandaOmron's arm and hand with two boxes on a plane, compiled from robosuite's own models; stepped by MuJoCo alone."""
    import mujoco
    from robosuite.models.grippers import gripper_factory
    from robosuite.models.robots import Panda
    rob, grip = Panda(idn=0), gripper_factory("PandaGripper", idn="0_right")
    rob.add_gripper(grip)
    sp = mujoco.MjSpec.from_string(rob.get_xml())
    sp.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, .1])
    for k, x in (("a", .5), ("b", .56)):
        b = sp.worldbody.add_body(name=f"{k}_main", pos=[x, 0, .03])
        b.add_freejoint(name=f"{k}_joint0")
        b.add_geom(name=f"{k}_g0", type=mujoco.mjtGeom.mjGEOM_BOX, size=[.02, .02, .02])
    m = sp.compile()
    return mujoco, m, mujoco.MjData(m)


class W0:                                                               # stands for v2_f028_worker.Sim: the one place a control step is made
    def __init__(self):
        mj, m, d = small_world()
        self.mj, self.m, self.d = mj, m, d
        self.env = types.SimpleNamespace(sim=types.SimpleNamespace(model=types.SimpleNamespace(_model=m), data=types.SimpleNamespace(_data=d, time=0.0)))
        self.qadr = np.array([m.jnt_qposadr[i] for i in range(m.njnt) if m.joint(i).name.startswith("robot0")][:7])
        self.vadr = np.array([m.jnt_dofadr[i] for i in range(m.njnt) if m.joint(i).name.startswith("robot0")][:7])
        self.fadr = np.array([m.jnt_qposadr[i] for i in range(m.njnt) if "finger_joint" in m.joint(i).name])
        self.site = next(i for i in range(m.nsite) if m.site(i).name.endswith("grip_site"))
        self.names, self.bids = {"a": "a", "b": "b"}, {k: m.body(f"{k}_main").id for k in "ab"}
        self.joints, self.ogeoms = {k: f"{k}_joint0" for k in "ab"}, {k: [f"{k}_g0"] for k in "ab"}
        self.obj, self.others, self.jrange, self.table_z, self.subgoal = "a", ["b"], np.array(AC.PANDA_RANGE), 0.8, {"skill": "reach_to_grasp"}
        self.robot = types.SimpleNamespace(gripper={"right": types.SimpleNamespace(current_action=np.zeros(1))})                 # stale, as after a kitchen reset
        self.env.robots = [types.SimpleNamespace(gripper={"right": types.SimpleNamespace(current_action=np.array([1.0, -1.0]))})]
        d.qpos[self.qadr] = [0, .5, 0, -1.9, 0, 2.4, .8]
        mj.mj_forward(m, d)

    def step(self, a):
        rng = np.random.normal(size=7)                                  # a consumer of the global generator, as the simulator is
        self.d.qvel[self.vadr] = 0.3 * np.asarray(a[:3]).repeat(3)[:7] + 0.01 * rng
        for _ in range(25):
            self.mj.mj_step(self.m, self.d)
        self.env.sim.data.time = self.d.time


class M0(W0):
    def monitor(self, grasped):
        return "contact with another object (b)" if self.d.time > 0.98 else None


def play(tmp=None, fail=False):
    import p1_record as RC
    s, marks, rec, trace = M0(), {"phase": None, "w": None, "stop": None}, None, []
    np.random.seed(3)
    keys = set(vars(s))
    if tmp is not None:
        rec = RC.Recorder(tmp, "w00", marks).install(W0, M0)
        rec.source = lambda: f"run{int(s.d.time > 0.5)}"
        if fail:
            rec._describe = lambda *a: 1 / 0
    try:
        for k in range(20):
            marks["phase"] = "preshape" if k < 3 else None
            s.step(np.array([.2, -.1, -.3, 0, 0, 0, -1, 0, 0, 0, 0, -1.0]))
            marks["stop"] = "contract: x" if k == 12 else None
            s.monitor(False)
            buf = np.empty(s.mj.mj_stateSize(s.m, s.mj.mjtState.mjSTATE_INTEGRATION))
            s.mj.mj_getState(s.m, s.d, buf, s.mj.mjtState.mjSTATE_INTEGRATION)
            trace.append(np.concatenate([buf, s.d.xpos.ravel(), s.d.geom_xpos.ravel(), s.d.efc_force.ravel(), s.d.ctrl, s.d.actuator_force]).tobytes())
        assert set(vars(s)) == keys                                      # nothing is stored on the simulator
        return trace, np.random.get_state()[1].tobytes() + bytes([np.random.get_state()[2] % 256]), s
    finally:
        if rec is not None:
            rec.close()


def test_recording_changes_no_bit_of_the_simulation_and_no_random_number(tmp_path):
    step0, mon0 = W0.step, M0.monitor
    a, b, c = play(), play(tmp_path / "p"), play(tmp_path / "q", fail=True)
    assert a[0] == b[0] == c[0] and a[1] == b[1] == c[1]                  # physics, forces, controls and generator: identical, also when the recorder itself fails
    assert W0.step is step0 and M0.monitor is mon0
    import p1_record as RC
    ok, bad = RC.completeness(tmp_path / "p")["w00"], RC.completeness(tmp_path / "q")["w00"]
    assert ok["complete"] and ok["rows"] == ok["steps"] == 20 and not bad["complete"] and bad["errors"] == 20


def test_the_record_holds_what_an_offline_clearance_needs(tmp_path):
    import mujoco
    _, _, s = play(tmp_path)
    idx = [json.loads(x) for x in (tmp_path / "w00_index.jsonl").read_text().splitlines()]
    assert [x.get("label") for x in idx[:2]] == ["run0", "run1"]           # one file per run
    z = [np.load(tmp_path / x["file"]) for x in idx if "file" in x]
    st = json.loads((tmp_path / f"model_{idx[0]['model']}.json").read_text())
    assert [g["name"].split("_", 2)[-1] for g in st["geoms"] if g["owner"] == "hand"] == ["hand_collision", "finger1_collision", "finger2_collision", "finger1_pad_collision", "finger2_pad_collision"]
    assert len(next(g for g in st["geoms"] if g["name"].endswith("hand_collision"))["mesh_vertices"]) > 20
    last = z[-1]
    assert np.allclose(last["hand_geom_pos"][-1], s.d.geom_xpos[[g["id"] for g in st["geoms"] if g["owner"] == "hand"]]) and np.allclose(last["object_qpos"][-1], [s.d.qpos[s.m.joint(f"{k}_joint0").qposadr[0]:][:7] for k in "ab"])
    d2 = mujoco.MjData(s.m)                                             # the joint positions alone rebuild every pose
    d2.qpos[s.qadr], d2.qpos[s.fadr] = last["qpos_arm"][-1], last["qpos_finger"][-1]
    mujoco.mj_kinematics(s.m, d2)
    assert np.abs(d2.site_xpos[s.site] - last["grip_pos"][-1]).max() < 2e-3
    assert (z[0]["phase"][:3] == "preshape").all() and any(x == "contract: x" for x in np.concatenate([y["stop"] for y in z])) and last["stop"][-1].startswith("contact")
    assert all((y["gripper_cmd"] == [1.0, -1.0]).all() for y in z)        # the live driver's command, not the stale robot's
    assert sum(len(y["c_row"]) for y in z) > 0 and z[0]["c_force"].shape[1] == 6


def test_the_recorder_gives_nothing_back():
    """Truth goes to files only: no action, planner or arm code mentions the recorder's data, and the bench only names the run."""
    assert "p1_record" not in "\n".join(x for x in (P1 / "p1_actions.py").read_text().splitlines() if not x.lstrip().startswith(("#", "MARKS =")))
    tree, used = ast.parse((P1 / "p1_bench.py").read_text()), set()
    fs = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name in ("recording", "opening_worker", "as_bench", "worker", "_worker")]
    assert len(fs) == 5
    for n in (x for f in fs for x in ast.walk(f)):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "rec" and isinstance(n.ctx, (ast.Load, ast.Store)):
            used.add(n.attr)
    assert used == {"source", "close"}
    acts = ast.parse((P1 / "p1_actions.py").read_text())
    reads = [n for n in ast.walk(acts) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == "MARKS" and isinstance(n.ctx, ast.Load)]
    assert not reads                                                     # the actions write notes, never read them


def test_a_worker_refuses_any_other_checkpoint(tmp_path):
    import hashlib
    import p1_record as RC
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    h, notes = hashlib.sha256(b"weights").hexdigest(), []

    class Base:
        closed = False

        def __init__(self, ckpt, log):
            self.proc = types.SimpleNamespace(args=["py", "serve", str(ckpt)])

        def close(self):
            Base.closed = True

    class Client(Base):
        pass
    undo = RC.checked_policy(Client, h, notes.append)
    Client(tmp_path, "log")
    undo()
    assert notes[-1]["ok"] and notes[-1]["sha256"] == h and "__init__" not in vars(Client)
    undo = RC.checked_policy(Client, "0" * 64, notes.append)
    with pytest.raises(SystemExit):
        Client(tmp_path, "log")
    undo()
    assert Base.closed and not notes[-1]["ok"] and BN.policy_sha256().startswith("9f8da81d")
