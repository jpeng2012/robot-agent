"""SCALE001-M10 capability transfer, fallback task (turn 120): CPU tests of the trusted evaluator adapter for
put_object_cabinet, the drawer stages, the evaluator consistency check and the C1 gates. No simulator, no GPU, no model
request. The task's own success formula is restated here from envs/put_object_cabinet.py for a stand-in task object; nothing
of the task's scripted expert is used."""
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_tr_cab as C  # noqa: E402
import m10_tr_cab_serve as SV  # noqa: E402

PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
M = C.model()
REF = C.q_ref(M)
CAB, OBJ, Z0 = "036_cabinet", "075_bread", 0.75
FINGERS = {"left": ["fl_link7", "fl_link8"], "right": ["fr_link7", "fr_link8"]}


# ------------------------------------------------------------------ a stand-in for the simulator's task object
class P:
    def __init__(self, p):
        self.p = p


class Obj:
    def __init__(self, p):
        self.pos = list(p)

    def get_pose(self):
        return P(list(self.pos))

    def get_name(self):
        return OBJ


class Cabinet:
    def __init__(self):
        self.q = [0.0, 0.0, 0.0]

    def get_qpos(self):
        return list(self.q)

    def get_qlimits(self):
        return [[0.0, 0.1782]] * 3

    def get_functional_point(self, i):
        assert i == 0
        return [0.0, 0.07 - self.q[0], 0.76, 1.0, 0.0, 0.0, 0.0]   # the point rides on the bottom drawer, which slides toward -y


class Robot:
    def __init__(self):
        self.l = self.r = 1.0

    def get_left_gripper_val(self):
        return self.l

    def get_right_gripper_val(self):
        return self.r

    def is_left_gripper_open(self):
        return self.l > 0.8

    def is_right_gripper_open(self):
        return self.r > 0.8


class Task:
    """check_success as envs/put_object_cabinet.py states it: it reads self.arm_tag and self.origin_z, which nothing here sets."""
    selected_modelname, selected_model_id = OBJ, 3

    def __init__(self, x):
        self.object, self.cabinet, self.robot, self.contacts = Obj([x, -0.15, Z0]), Cabinet(), Robot(), []

    def check_success(self):
        o, t = self.object.get_pose().p, self.cabinet.get_functional_point(0)
        tag = abs(o[0] - t[0]) < 0.05 and abs(o[1] - t[1]) < 0.05
        return ((o[2] - self.origin_z) > 0.007 and (o[2] - self.origin_z) < 0.12 and tag
                and (self.robot.is_left_gripper_open() if self.arm_tag == "left" else self.robot.is_right_gripper_open()))


def make_rt(task_name=SV.TASK):
    class Env:
        def __init__(self, task):
            self.task_name, self._env, self.episode_index, self._step_count = task_name, task, 0, 0
            self.script, self.priv = [], []

        def _priv(self, flag):
            E = self._env
            self.priv.append({"step": self._step_count, "objects": {OBJ: [round(v, 6) for v in E.object.pos] + [1.0, 0.0, 0.0, 0.0]},
                              "articulations": {CAB: {"qpos": [round(v, 6) for v in E.cabinet.q], "root": [0.0, 0.155, 0.96, 1.0, 0.0, 0.0, 0.0]}},
                              "contacts": [list(c) for c in E.contacts], "is_success": flag})

        def reset(self, seed=None, **kw):
            self._step_count, self.priv = 0, []
            self._priv(None)
            return {"obs": seed}, {"is_success": False}

        def step(self, action):
            self._step_count += 1
            if self.script:
                self.script.pop(0)(self._env)
            s = bool(self._env.check_success())
            self._priv(s)
            return {"obs": self._step_count}, float(s), s, False, {"is_success": s, "step": self._step_count}

        def close(self):
            pass

    class RT:
        RoboTwinEnv = Env
    return RT


def read(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines()]


def hdr(seed=1):
    return {"kind": "header", "task": SV.TASK, "seed": seed, "finger_links": FINGERS,
            "articulations": [{"name": CAB, "dof": 3, "joints": ["joint_1", "joint_2", "joint_3"], "limits": [[0.0, 0.1782]] * 3, "links": ["base", "link_0", "link_1", "link_2", "link_3"]}]}


def act(q=None, obj=None, grip=None, contacts=None, other=None):
    """One scripted step: set the bottom drawer, the object position, a gripper value, the contact list."""
    def f(E):
        if q is not None:
            E.cabinet.q[0] = q
        if other is not None:
            E.cabinet.q[1] = other
        if obj is not None:
            E.object.pos = list(obj)
        if grip is not None:
            setattr(E.robot, grip[0], grip[1])
        if contacts is not None:
            E.contacts = contacts
    return f


def story(kind, x=0.25):
    """Scripted episodes. The object is on the side of x; the other arm is the drawer arm by the task's design."""
    o, d = ("r", "fr_link7") if x > 0 else ("l", "fl_link7")
    dr = "fl_link7" if x > 0 else "fr_link7"
    grab = [act(contacts=[[d, OBJ, 0.1]], grip=(o, 0.0))]
    pull = lambda to: [act(contacts=[[d, OBJ, 0.1], [dr, "link_1", 0.1]])] + [act(q=to * k / 4) for k in range(1, 5)]  # noqa: E731
    carry = [act(obj=[x, -0.15, Z0 + 0.1]), act(obj=[0.0, 0.07 - 0.16, Z0 + 0.1])]
    drop = [act(obj=[0.0, 0.07 - 0.16, Z0 + 0.02]), act(grip=(o, 1.0), contacts=[])]
    return {"success": grab + pull(0.16) + carry + drop,
            "no_contact": grab + [act()] * 4,
            "stalled": grab + [act(contacts=[[d, OBJ, 0.1], [dr, "link_1", 0.1]])] + [act()] * 3,
            "partial": grab + pull(0.04) + [act()] * 2,
            "placement": grab + pull(0.16) + carry + [act(obj=[0.2, -0.3, Z0]), act(grip=(o, 1.0), contacts=[])],
            "held": grab + pull(0.16) + carry + [act(obj=[0.0, 0.07 - 0.16, Z0 + 0.02])] + [act()] * 2,
            "other": grab + [act(contacts=[[dr, "link_2", 0.1]])] + [act(other=0.1)] * 2}[kind]


def run(tmp_path, kind="success", x=0.25, seed=1, mutate=None):
    """(privileged header, privileged rows, adapter header, adapter rows, official success) of one scripted episode."""
    RT = make_rt()
    SV.install(RT, tmp_path)
    env = RT.RoboTwinEnv(Task(x))
    env.script = list(story(kind, x))
    env.reset(seed=seed)
    done = False
    while env.script and not done:
        _, _, done, _, _ = env.step(None)
    e = read(tmp_path / f"evalcheck_{SV.TASK}_seed{seed}_ep00.jsonl")
    out = [hdr(seed), env.priv, e[0], e[1:], done]
    if mutate:
        mutate(out)
    return out


def lab(ep, instr="same"):
    return C.label(ep[0], ep[1], ep[2], ep[3], ep[4], ep[2]["arm"] if instr == "same" and ep[2] else instr, M)


# ------------------------------------------------------------------ the defect and the scene rule
def test_without_the_adapter_the_success_check_cannot_run():
    env = make_rt().RoboTwinEnv(Task(0.25))
    env.reset(seed=1)
    with pytest.raises(AttributeError):
        env.step(None)


def test_the_scene_rule_is_the_tasks_own_and_refuses_unusable_positions():
    assert SV.scene_state([0.25, -0.15, 0.75]) == ("right", 0.75) and SV.scene_state([-0.25, -0.15, 0.74]) == ("left", 0.74)
    assert SV.scene_state([0.0, 0.0, 0.7])[0] == "left"                                                  # the task's rule: right only when x > 0
    for bad in (None, [0.1, 0.2], [0.1, 0.2, float("nan")], [0.1, 0.2, "0.3"], [0.1, 0.2, float("inf")], [True, 0.0, 0.0]):
        with pytest.raises(ValueError):
            SV.scene_state(bad)


@pytest.mark.parametrize("x, arm", [(0.25, "right"), (-0.25, "left")])
def test_the_adapter_sets_both_values_from_the_scene_and_the_unchanged_check_completes(tmp_path, x, arm):
    h, rows, eh, er, done = run(tmp_path, "success", x)
    assert done and eh["arm"] == arm and eh["origin_z"] == Z0 and eh["object_name"] == OBJ and eh["prior_arm"] is None and eh["trusted"] is True
    assert len(er) == len(rows) and er[0]["is_success"] is None and er[-1]["is_success"] is True and all("error" not in r for r in er)
    assert er[-1]["drawers"][0] == 0.16 and er[-1]["point"][1] == pytest.approx(0.07 - 0.16)


def test_the_adapter_replaces_stale_values_and_never_changes_a_reply(tmp_path):
    RT = make_rt()
    plain = make_rt().RoboTwinEnv(Task(-0.25))
    plain._env.arm_tag, plain._env.origin_z = "left", Z0
    SV.install(RT, tmp_path)
    env = RT.RoboTwinEnv(Task(-0.25))
    env._env.arm_tag, env._env.origin_z = "right", 0.1                                                   # left by a previous scene
    assert env.reset(seed=5) == plain.reset(seed=5) and env._env.arm_tag == "left" and env._env.origin_z == Z0
    for s in story("success", -0.25):
        s(env._env), s(plain._env)
        env.script, plain.script = [], []
        assert env.step(None) == plain.step(None)
    e = read(tmp_path / f"evalcheck_{SV.TASK}_seed5_ep00.jsonl")
    assert e[0]["prior_arm"] == "right" and e[0]["prior_origin_z"] == 0.1 and e[-1]["is_success"] is True
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"evalcheck_{SV.TASK}_seed5_ep00.jsonl"]


def test_the_adapter_fails_closed_at_reset(tmp_path):
    RT = make_rt("open_laptop")
    SV.install(RT, tmp_path)
    with pytest.raises(RuntimeError, match="is for put_object_cabinet"):
        RT.RoboTwinEnv(Task(0.25)).reset(seed=1)
    for breakit in (lambda t: delattr(t, "object"), lambda t: setattr(t.object, "pos", [0.1, float("nan"), 0.7]), lambda t: delattr(t, "cabinet")):
        RT = make_rt()
        SV.install(RT, tmp_path)
        t = Task(0.25)
        breakit(t)
        env = RT.RoboTwinEnv(t)
        env._priv = lambda flag: None                                                                    # the stand-in's own recorder is not under test
        with pytest.raises(RuntimeError, match="no scene state"):
            env.reset(seed=2)
        assert not hasattr(t, "arm_tag") and not hasattr(t, "origin_z")


def test_a_row_that_cannot_be_read_is_recorded_and_the_reply_is_kept(tmp_path):
    RT = make_rt()
    SV.install(RT, tmp_path)
    env = RT.RoboTwinEnv(Task(0.25))
    env.reset(seed=3)
    env._env.cabinet.get_functional_point = lambda i: None
    with pytest.raises(TypeError):                                                                       # the task's own check fails on it; the adapter adds nothing
        env.step(None)
    env._env.cabinet = Cabinet()
    env._env.robot.get_left_gripper_val = lambda: 1 / 0
    assert env.step(None)[4]["is_success"] is False
    assert "ZeroDivisionError" in read(tmp_path / f"evalcheck_{SV.TASK}_seed3_ep00.jsonl")[-1]["error"]


def test_the_adapter_has_no_access_to_the_expert_and_computes_no_success():
    src = (ROOT / "m10_tr_cab_serve.py").read_text()
    tree = ast.parse(src)
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not names & {"play_once", "check_success", "take_action", "set_qpos", "set_pose", "random", "seed_everything"}
    assert {n.names[0].name for n in ast.walk(tree) if isinstance(n, ast.Import)} == {"json", "math", "os", "m10_tr_serve"}


# ------------------------------------------------------------------ drawer stages and classes
def test_the_drawer_label_needs_the_cabinets_joints_and_limits():
    D, why = C.drawer(hdr(), M)
    assert why is None and D["joint"] == "joint_1" and D["index"] == 0 and D["link"] == "link_1" and D["others"] == [1, 2]
    for bad in ({"articulations": []}, {"articulations": hdr()["articulations"] * 2}, {},
                {"articulations": [{**hdr()["articulations"][0], "limits": [[0.0, 0.66]] * 3}]}, {"articulations": [{**hdr()["articulations"][0], "joints": ["joint_1"]}]}):
        assert C.drawer(bad, M)[0] is None


@pytest.mark.parametrize("x", [0.25, -0.25])
@pytest.mark.parametrize("kind, cls", [("success", "success"), ("no_contact", "no_drawer_contact"), ("stalled", "drawer_contact_no_movement"),
                                       ("partial", "drawer_partial_opening"), ("placement", "drawer_open_placement_failure"),
                                       ("held", "drawer_open_placement_failure"), ("other", "other_drawer_moved")])
def test_each_stage_is_told_apart_for_both_arm_assignments(tmp_path, kind, cls, x):
    ep = run(tmp_path, kind, x)
    r = lab(ep)
    r["status"] = "official_success" if ep[4] else "official_failure"
    assert r["label_ok"] and r["evaluator_state"] == "ok" and r["evaluator_why"] is None and C.classify(r, REF) == cls
    assert r["object_arm"] == ("right" if x > 0 else "left") and r["drawer_arm_by_design"] == ("left" if x > 0 else "right")
    if kind in ("stalled", "partial", "success"):
        assert r["drawer_contact_arms"] == [r["drawer_arm_by_design"]] and r["first_drawer_contact_row"] is not None
    if kind == "partial":
        assert r["drawer_max"] == 0.04 and r["first_move_row"] is not None and r["first_reference_row"] is None and not r["object_carried"]
    if kind == "held":                                                                                   # in place, never released: the gripper term, not the drawer
        assert r["object_in_window"] and r["in_window_gripper_closed"] and r["object_carried"]
    if kind == "placement":
        assert r["object_carried"] and r["first_reference_row"] is not None and r["drawer_end"] == 0.16
    if kind == "other":
        assert r["other_drawer_max"] == 0.1 and r["drawer_contact_rows"] == 0 and r["other_drawer_contact_rows"] > 0
    if kind == "success":
        assert r["drawer_at_success"] == 0.16 and r["object_in_window"]


# ------------------------------------------------------------------ evaluator state: missing and inconsistent
def _drop_rows(ep):
    ep[3] = ep[3][:-1]


def _error_row(ep):
    ep[3][2] = {"step": 2, "error": "KeyError: x"}


def _no_priv_object(ep):
    for r in ep[1]:
        r["objects"] = {}


@pytest.mark.parametrize("mutate, why", [(lambda ep: ep.__setitem__(2, None), "no header"), (_drop_rows, "rows for"), (_error_row, "row 2 is incomplete"),
                                          (_no_priv_object, "no position of the task object"), (lambda ep: ep[2].pop("origin_z"), "no header")])
def test_missing_state_is_reported_and_never_guessed(tmp_path, mutate, why):
    ep = run(tmp_path, "success", mutate=mutate)
    r = C.label(ep[0], ep[1], ep[2], ep[3], ep[4], "right", M)
    assert r["label_ok"] and r["evaluator_state"] == "missing_state" and why in r["evaluator_why"] and r["object_arm"] is None


def _set(k, v, row=None):
    def f(ep):
        for i, e in enumerate(ep[3]):
            if row is None or i == row:
                e[k] = v
    return f


def _priv_x(ep):
    for r in ep[1]:
        r["objects"][OBJ][0] = -abs(r["objects"][OBJ][0]) - 0.2


def _priv_z(ep):
    ep[1][0]["objects"][OBJ][2] += 0.001


def _drawer(ep):
    ep[1][3]["articulations"][CAB]["qpos"][0] += 0.01


def _flag(ep):
    ep[1][2]["is_success"] = ep[3][2]["is_success"] = True


def _gripper(ep):
    ep[3][-1]["open_right"] = False


def _closed(ep):
    for e, r in zip(ep[3], ep[1]):
        e["drawers"][0] = 0.0
        r["articulations"][CAB]["qpos"][0] = 0.0


@pytest.mark.parametrize("mutate, why", [(_set("arm_now", "left", 3), "changed during"), (_set("origin_z_now", 0.5, 3), "changed during"),
                                          (lambda ep: ep[2].__setitem__("arm", "left"), "changed during"), (lambda ep: ep[2].__setitem__("seed", 9), "another task or seed"),
                                          (lambda ep: ep[2].__setitem__("object_position", [-0.25, -0.15, Z0]), "not the rule applied"),
                                          (_priv_x, "recomputed from the privileged record"), (_priv_z, "recomputed from the privileged record"),
                                          (_drawer, "differs from the privileged record at row 3"), (_flag, "before the last row"),
                                          (_gripper, "differs from the recomputed check"), (_closed, "target drawer closed"),
                                          (lambda ep: ep.__setitem__(4, False), "client's outcome differs")])
def test_inconsistent_state_is_reported(tmp_path, mutate, why):
    ep = run(tmp_path, "success", mutate=mutate)
    r = C.label(ep[0], ep[1], ep[2], ep[3], ep[4], "right", M)
    assert r["evaluator_state"] == "inconsistent_state" and why in r["evaluator_why"]


def test_the_generators_arm_is_a_cross_check_only(tmp_path):
    ep = run(tmp_path, "success")
    assert lab(ep, "left")["evaluator_state"] == "inconsistent_state" and "instruction generator reports the left arm" in lab(ep, "left")["evaluator_why"]
    r = lab(ep, None)
    assert r["evaluator_state"] == "ok" and r["notes"] == ["the instruction generator reported no arm for this seed"]
    src = (ROOT / "m10_tr_cab_serve.py").read_text()
    assert "instruction" not in src.split('"""', 2)[2]                                                    # the adapter never sees the generator's value


def test_a_last_row_just_outside_the_window_is_a_latch_note_only_with_the_gripper_open(tmp_path):
    def nudge(ep):
        ep[3][-1]["object"][1] -= 0.055                                                                  # 5 mm outside the 0.05 m window, inside the 0.01 m latch tolerance
        ep[1][-1]["objects"][OBJ][1] -= 0.055
    r = lab(run(tmp_path, "success", mutate=nudge))
    assert r["evaluator_state"] == "ok" and r["notes"] == ["success latched inside the last step"]


def test_a_joint_only_difference_is_not_an_evaluator_defect(tmp_path):
    ep = run(tmp_path, "placement")                                                                      # drawer open past the reference, task not completed
    r = lab(ep)
    assert r["evaluator_state"] == "ok" and r["first_reference_row"] is not None and ep[4] is False


# ------------------------------------------------------------------ gates
def E(cls, n, arm="left", steps=300):
    base = {"label_ok": True, "evaluator_state": "ok", "observations_missing": None, "notes": [], "drawer_arm_by_design": arm, "steps": steps, "other_drawer_max": 0.0}
    spec = {"success": ("official_success", 0.16, 9), "open_fail": ("official_failure", 0.16, 9), "partial": ("official_failure", 0.04, 9),
            "stalled": ("official_failure", 0.0, 9), "no_contact": ("official_failure", 0.0, 0), "shallow_success": ("official_success", 0.05, 9)}[cls]
    return [{**base, "status": spec[0], "drawer_max": spec[1], "drawer_contact_rows": spec[2], "seed": 17000 + i} for i in range(n)]


def test_go_needs_a_drawer_gap_completion_after_opening_and_successes():
    g = C.gates(20, E("success", 8) + E("partial", 4) + E("stalled", 3) + E("open_fail", 3) + E("no_contact", 2), REF)
    assert g["go"] and g["at_reference"]["at_drawer_failures"] == 7 and g["unsuitable_because"] == [] and g["at_smallest_successful_opening"] is None
    assert g["G4_at_drawer_failures_with_left_drawer_arm"] == 7 and g["G4_successes_within_upstream_step_limit"] == 8


@pytest.mark.parametrize("eps, gate, why", [
    (E("success", 18) + E("partial", 2), "G3_drawer_gap", "the policy leaves no gap (too few failures)"),
    (E("success", 8) + E("no_contact", 8) + E("open_fail", 4), "G3_drawer_gap", "the failures are not at the drawer (reaching, the wrong drawer, or the object and placement stages)"),
    (E("success", 3) + E("open_fail", 9) + E("partial", 8), "G3b_completion_follows_opening", "placement after a sufficient opening mostly fails, so a drawer repair would not show in task completion"),
    (E("success", 2) + E("partial", 16) + E("open_fail", 2), "G3c_preservation_cases", "too few successes to check preservation"),
    (E("partial", 20), "G3b_completion_follows_opening", "too few successes to check preservation")])
def test_no_go_and_the_unsuitability_reason(eps, gate, why):
    g = C.gates(20, eps, REF)
    assert g["go"] is False and g[gate] is False and why in g["unsuitable_because"]


def test_a_low_overall_success_rate_alone_is_not_a_go():
    g = C.gates(20, E("success", 4) + E("no_contact", 10) + E("open_fail", 4) + E("partial", 2), REF)   # 20% completion, two failures at the drawer
    assert g["go"] is False and g["G3_drawer_gap"] is False and g["official_failures"] == 16


def test_the_gates_must_also_hold_at_the_smallest_successful_opening():
    eps = E("success", 7) + E("shallow_success", 1) + [{**e, "drawer_max": 0.055} for e in E("partial", 5)] + E("open_fail", 2) + E("no_contact", 5)
    g = C.gates(20, eps, REF)
    assert g["at_reference"]["G3_drawer_gap"] and g["at_smallest_successful_opening"]["reference_opening_m"] == 0.05
    assert g["at_smallest_successful_opening"]["at_drawer_failures"] == 0 and g["G3_drawer_gap"] is False and g["go"] is False


def test_one_unqualified_episode_or_missing_observation_stops_the_go():
    ok = E("success", 8) + E("partial", 7) + E("open_fail", 3) + E("no_contact", 2)
    assert C.gates(20, ok, REF)["go"]
    for k, v in (("evaluator_state", "inconsistent_state"), ("evaluator_state", "missing_state"), ("label_ok", False)):
        g = C.gates(20, [{**ok[0], k: v}] + ok[1:], REF)
        assert g["G2_evaluator_state_and_label"] is False and g["go"] is False
    assert C.gates(20, [{**ok[0], "observations_missing": "camera"}] + ok[1:], REF)["G5_observations"] is False
    assert C.gates(17, ok, REF)["G1_evaluator_compatibility"] is False
    g = C.gates(20, ok[:17] + [{"seed": 1, "status": "interrupted"}, {"seed": 2, "status": "ambiguous"}], REF)
    assert g["G1_evaluator_compatibility"] is False and g["missing_not_failures"]["interrupted"] == 1 and g["official"] == 17


# ------------------------------------------------------------------ model facts, manifest, run-once
def test_the_reference_opening_is_derived_from_the_model_and_no_threshold_of_the_task_is_changed():
    g = M["geometry_m_model_frame"]
    assert REF == pytest.approx(g["frame_front_plane_z"] - g["functional_point"][2]) and M["derived"]["least_opening_for_any_success_m"] < REF < M["model"]["limit_m"][1]
    assert M["model"]["limit_m"][1] == pytest.approx(M["model"]["limit_unscaled"][1] * M["model"]["scale"])
    assert (C.XY_M, C.Z_LO_M, C.Z_HI_M) == (0.05, 0.007, 0.12) == (M["official_check"]["xy_m"], *M["official_check"]["z_above_origin_m"])
    assert C.MOVE_M < M["derived"]["least_opening_for_any_success_m"]


def test_the_seed_blocks_are_new_and_the_held_out_block_is_reserved():
    assert C.SEEDS == list(range(17000, 17020)) and C.RESERVED == (17100, 17139) and C.B.SEEDS == C.SEEDS and C.B.RESERVED == C.RESERVED
    import m10_mw_e0 as E0
    import m10_tr_t1 as T1
    assert E0.TASK == "open_microwave" and T1.B.TASK == "open_laptop" and C.B.TASK == "put_object_cabinet" and len({id(E0), id(T1.B), id(C.B)}) == 3
    assert not set(C.SEEDS) & (set(E0.SEEDS) | set(T1.SEEDS)) and C.B.LABEL == "tr_c1" and C.B.WORK.name == "m10trc"


def test_the_launcher_is_the_frozen_one_with_the_server_mount_changed():
    d = C.launcher_diff()
    assert len(d) == 1 and "m10_tr_cab_serve.py:/m0/serve_m1b2.py:ro" in d[0][1] and "scale001_serve_m3.py:/m0/serve_m1b2.py:ro" in d[0][0]
    assert hashlib.sha256(C.LAUNCHER.read_bytes()).hexdigest() == C.LAUNCHER_SHA256


def test_no_authorization_exists_and_a_run_is_refused(tmp_path, monkeypatch):
    # C1 ran once on 2026-12-15 (user turn 121): the authorization is consumed, and the traces alone refuse a second run
    assert not C.B.AUTH.exists() and C.refusal() == "no C1 authorization from the user" and "claim" in C.B.traces() and "run record" in C.B.traces()
    monkeypatch.setattr(C.B, "AUTH", tmp_path / "a.json")
    C.B.AUTH.write_text(json.dumps({"authorized": True, "authorized_by": "user", "manifest": C.manifest()}))
    assert C.refusal() == "C1 has already run; it runs once"
    monkeypatch.setattr(C.B, "traces", lambda: [])
    C.B.AUTH.write_text(json.dumps({"authorized": True, "authorized_by": "user", "manifest": {**C.manifest(), "seeds": [1]}}))
    assert C.refusal() == "the authorization is for different files or limits"
    C.B.AUTH.write_text(json.dumps({"authorized": True, "authorized_by": "user", "manifest": C.manifest()}))
    assert C.refusal() is None
    monkeypatch.setattr(C.B, "traces", lambda: ["claim"])
    assert C.refusal() == "C1 has already run; it runs once"


def test_the_committed_manifest_is_the_current_one_and_the_single_run_is_recorded():
    m = C.manifest()
    assert json.loads((C.DOCS / "manifest_c1.json").read_text()) == m
    assert m["task"] == "put_object_cabinet" and m["caps"]["episodes_max"] == 20 and m["caps"]["api_usd"] == 0 and m["official_check"]["unchanged"] is True
    assert {"m10_tr_cab.py", "m10_tr_cab_serve.py", "m10_tr_serve.py", "m10_mw_e0.py"} <= set(m["modules_sha256"])
    used = json.loads((C.DOCS / "run/c1_authorization_consumed.json").read_text())
    assert used["manifest"] == m and used["manifest_file_sha256"] == hashlib.sha256((C.DOCS / "manifest_c1.json").read_bytes()).hexdigest()
    assert used["manifest_file_sha256"] == "623f41d5d89c67401edade10fe40d280462fc185c72d0dc78c7d70295b7ee3e8"
    run = json.loads((C.DOCS / "run/run_record.json").read_text())
    assert run["end"] == "complete" and run["retry"] is None and [s["step"] for s in run["steps"]] == ["tr_c1"] and not (C.B.RUNS / "tr_c1_x").exists()
    res = json.loads(C.B.RESULT.read_text())
    g = res["gates"]
    assert res["record_problem"] is None and g["official"] == 20 and g["official_successes"] == 18 and g["evaluator_states"] == {"ok": 20, "missing_state": 0, "inconsistent_state": 0}
    assert g["go"] is False and g["G3_drawer_gap"] is False and g["at_reference"]["at_drawer_failures"] == 0 and g["at_smallest_successful_opening"] is None
    assert g["unsuitable_because"] == ["the policy leaves no gap (too few failures)"]


def test_the_real_driver_configuration_is_the_cabinet_baseline():
    r = subprocess.run([str(PY), "-B", "m10_tr_cab.py", "check"], cwd=ROOT, capture_output=True, text=True, timeout=300)
    d = json.loads(r.stdout)
    assert len(d["bad"]) == 1 and d["bad"][0].startswith("C1 has already run (claim, run record") and d["authorization"] == "no C1 authorization from the user"
    assert d["effective"]["task"] == d["effective"]["cfg_task"] == "put_object_cabinet" and d["effective"]["episode_steps"] == 1200
    assert d["effective"]["launcher"].endswith("docs/scale001/m10/transfer/run_tr_cab.sh") and d["effective"]["program"].endswith("fixtures/abstain.py")


def test_the_laptop_stage_and_the_library_are_untouched_and_no_grant_is_active():
    import m7_library_execution as LX
    import m10_tr_library as TL
    assert LX.grant_refusal(TL.grant_proposal(), "m10_tr") is not None
    assert json.loads((TL.OUT / "grant_proposal.json").read_text())["status"].startswith("PROPOSAL ONLY")
    assert sorted(p.name for p in (ROOT / "docs/scale001/m10/transfer").rglob("*authorization*.json")) == ["c1_authorization_consumed.json", "t1_authorization_consumed.json"]
