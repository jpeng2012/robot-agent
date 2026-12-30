"""SCALE001-M10 capability transfer, stage T0 (turn 118): CPU tests of the trusted evaluator adapter for open_laptop, the lid
label, the evaluator consistency check, the T1 gates and the experiment-scoped library. No simulator, no GPU, no model request.
The task's own success formula is restated here from envs/open_laptop.py for a stand-in task object; nothing of the task's
scripted expert is used."""
import ast
import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_tr_serve as SV  # noqa: E402
import m10_tr_t1 as T  # noqa: E402

PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
MODELS = T.variants()
NAME = "015_laptop"


def yaw(deg):
    """[w, x, y, z] of a turn about the vertical axis."""
    return [math.cos(math.radians(deg) / 2), 0.0, 0.0, math.sin(math.radians(deg) / 2)]


LEFT_Q, RIGHT_Q = yaw(70.0), yaw(110.0)                     # the laptop's base pose is a quarter turn; the scene turns it to either side


# ------------------------------------------------------------------ a stand-in for the simulator's task object
class Pose:
    def __init__(self, q):
        self.q = q


class Laptop:
    def __init__(self, q, lim=(-2.0, 1.0), qpos=None, tip=(0.0, 0.0, 1.0)):
        self.q, self.lim, self.tip = q, list(lim), list(tip)
        self.qpos = lim[0] + (lim[1] - lim[0]) * 0.2 if qpos is None else qpos

    def get_pose(self):
        return Pose(self.q)

    def get_qlimits(self):
        return [self.lim]

    def get_qpos(self):
        return [self.qpos]

    def get_contact_point(self, i):
        assert i == 1
        return self.tip + [1.0, 0.0, 0.0, 0.0]


class Robot:
    def __init__(self):
        self.left, self.right = [-0.3, 0.0, 1.0], [0.3, 0.0, 1.0]

    def get_left_tcp_pose(self):
        return self.left + [1.0, 0.0, 0.0, 0.0]

    def get_right_tcp_pose(self):
        return self.right + [1.0, 0.0, 0.0, 0.0]


class Task:
    """check_success as envs/open_laptop.py states it: it reads self.arm_tag, which nothing here sets."""
    def __init__(self, laptop):
        self.laptop, self.robot = laptop, Robot()

    def check_success(self, target=0.4):
        limit = self.laptop.get_qlimits()[0]
        qpos = self.laptop.get_qpos()
        rotate_pose = self.laptop.get_contact_point(1)
        tip_pose = self.robot.get_left_tcp_pose() if self.arm_tag == "left" else self.robot.get_right_tcp_pose()
        dis = math.sqrt(sum((a - b) ** 2 for a, b in zip(tip_pose[:3], rotate_pose[:3])))
        return qpos[0] >= limit[0] + (limit[1] - limit[0]) * target and dis < 0.1


def make_rt(task_name="open_laptop"):
    class Env:
        def __init__(self, task):
            self.task_name, self._env, self.episode_index, self._step_count, self.closed = task_name, task, 0, 0, False

        def reset(self, seed=None, **kw):
            self._step_count = 0
            return {"obs": seed}, {"is_success": False}

        def step(self, action):
            self._step_count += 1
            s = bool(self._env.check_success())
            return {"obs": self._step_count}, float(s), s, False, {"is_success": s, "step": self._step_count}

        def close(self):
            self.closed = True

    class RT:
        RoboTwinEnv = Env
    return RT


def read(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines()]


# ------------------------------------------------------------------ the defect and the acting-arm rule
def test_without_the_adapter_the_success_check_cannot_run():
    RT = make_rt()
    env = RT.RoboTwinEnv(Task(Laptop(LEFT_Q)))
    env.reset(seed=1)
    with pytest.raises(AttributeError):
        env.step(None)


def test_the_face_product_is_the_rotation_matrix_entry_the_task_uses():
    def r00(q):                                              # transforms3d.quaternions.quat2mat, entry [0, 0], written out independently
        w, x, y, z = q
        s = 2.0 / (w * w + x * x + y * y + z * z)
        return 1.0 - (y * y * s + z * z * s)
    rnd = random.Random(0)
    for _ in range(500):
        q = [rnd.uniform(-2, 2) for _ in range(4)]           # not normalized, as the task's own base pose [0.7, 0, 0, 0.7] is not
        assert abs(SV.face_prod(q) - r00(q)) < 1e-12
    assert abs(SV.face_prod(yaw(90.0))) < 1e-12 and abs(SV.face_prod([0.7, 0, 0, 0.7])) < 1e-12


@pytest.mark.parametrize("deg,arm", [(60.0, "left"), (89.0, "left"), (91.0, "right"), (150.0, "right")])
def test_the_acting_arm_follows_the_side_the_laptop_is_turned_to(deg, arm):
    assert SV.acting_arm(yaw(deg))[0] == arm
    assert SV.acting_arm([2 * v for v in yaw(deg)])[0] == arm          # scale of the quaternion does not matter


def test_a_face_product_of_exactly_zero_gives_the_right_arm_as_upstream_does():
    assert SV.acting_arm([1.0, 0.0, 1.0, 0.0])[0] == "right" and SV.face_prod([1.0, 0.0, 1.0, 0.0]) == 0.0


@pytest.mark.parametrize("q", [None, [1, 0, 0], [1, 0, 0, float("nan")], [1, 0, 0, float("inf")], [0, 0, 0, 0], ["1", 0, 0, 0], [True, 0, 0, 0]])
def test_a_pose_that_is_not_a_direction_gives_no_arm(q):
    with pytest.raises(ValueError):
        SV.acting_arm(q)


# ------------------------------------------------------------------ the adapter around a stand-in environment
@pytest.mark.parametrize("q,arm,other", [(LEFT_Q, "left", "right"), (RIGHT_Q, "right", "left")])
def test_both_arms_valid_completion_and_the_two_ways_to_fail(tmp_path, q, arm, other):
    RT = make_rt()
    SV.install(RT, tmp_path)
    task = Task(Laptop(q))
    env = RT.RoboTwinEnv(task)
    env.reset(seed=7)
    assert task.arm_tag == arm
    thr = task.laptop.lim[0] + 3.0 * 0.4
    assert env.step(None)[2] is False                                             # lid at its reset state
    task.laptop.qpos = thr + 0.01
    assert env.step(None)[2] is False                                             # lid open, acting hand away
    setattr(task.robot, other, [0.0, 0.0, 1.05])
    assert env.step(None)[2] is False                                             # the OTHER hand at the lid does not count
    setattr(task.robot, arm, [0.0, 0.05, 1.0])
    task.laptop.qpos = thr - 0.01
    assert env.step(None)[2] is False                                             # hand at the lid, lid short of the threshold
    task.laptop.qpos = thr
    out = env.step(None)
    assert out[2] is True and out[4] == {"is_success": True, "step": 5}             # valid completion; the reply is the environment's own
    rows = read(tmp_path / "evalcheck_open_laptop_seed7_ep00.jsonl")
    assert rows[0]["arm"] == arm and rows[0]["trusted"] is True and rows[0]["prior_arm"] is None and rows[0]["seed"] == 7
    assert [r["step"] for r in rows[1:]] == [0, 1, 2, 3, 4, 5] and [r["is_success"] for r in rows[1:]] == [None, False, False, False, False, True]
    assert all(r["arm_now"] == arm for r in rows[1:]) and rows[-1][f"d_{arm}"] == 0.05 and rows[4][f"d_{other}"] == 0.05


def test_the_arm_of_the_previous_scene_is_replaced_at_every_reset(tmp_path):
    RT = make_rt()
    SV.install(RT, tmp_path)
    task = Task(Laptop(LEFT_Q))
    env = RT.RoboTwinEnv(task)
    env.reset(seed=1)
    task.laptop.q = RIGHT_Q                                                        # the next scene turns the laptop the other way
    env.reset(seed=2)
    assert task.arm_tag == "right"
    h = read(tmp_path / "evalcheck_open_laptop_seed2_ep01.jsonl")[0]
    assert h["arm"] == "right" and h["prior_arm"] == "left"
    assert len(read(tmp_path / "evalcheck_open_laptop_seed1_ep00.jsonl")) == 2      # the first file was closed with its header and row 0


@pytest.mark.parametrize("case", ["no_laptop", "nan", "zero", "other_task"])
def test_missing_state_refuses_the_reset_and_leaves_no_arm(tmp_path, case):
    RT = make_rt("turn_switch" if case == "other_task" else "open_laptop")
    SV.install(RT, tmp_path)
    task = Task(Laptop({"nan": [float("nan"), 0, 0, 1], "zero": [0, 0, 0, 0]}.get(case, LEFT_Q)))
    if case == "no_laptop":
        del task.laptop
    with pytest.raises(RuntimeError):
        RT.RoboTwinEnv(task).reset(seed=3)
    assert not hasattr(task, "arm_tag") and list(tmp_path.iterdir()) == []


def test_a_row_that_cannot_be_read_is_recorded_and_never_changes_the_reply(tmp_path):
    RT = make_rt()
    SV.install(RT, tmp_path)
    task = Task(Laptop(LEFT_Q))
    env = RT.RoboTwinEnv(task)
    env.reset(seed=4)
    real = task.robot.get_right_tcp_pose
    task.robot.get_right_tcp_pose = lambda: (_ for _ in ()).throw(ValueError("gone"))
    assert env.step(None)[4] == {"is_success": False, "step": 1}
    task.robot.get_right_tcp_pose = real
    env.step(None)
    env.close()
    rows = read(tmp_path / "evalcheck_open_laptop_seed4_ep00.jsonl")
    assert rows[2] == {"step": 1, "error": "ValueError: gone"} and "error" not in rows[3] and env.closed


def test_the_adapter_never_judges_success_calls_the_expert_or_imports_the_benchmark():
    tree = ast.parse((ROOT / "m10_tr_serve.py").read_text())
    calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert not calls & {"check_success", "play_once", "set_qpos", "set_pose", "take_action", "setup_demo", "seed"}
    imports = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imports == {"json", "math", "os"}
    assert {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)} == {"arm_tag", "reset", "step", "close"}


def test_the_frozen_server_is_run_unchanged_up_to_its_final_call():
    src = (ROOT / SV.FROZEN).read_text()
    head = SV.body(src)
    assert head + SV.CALL == src and "P.install(RT" in head and "SC.install(RT" in head and head.rstrip().endswith("import main  # noqa: E402")
    compile(head, SV.FROZEN, "exec")
    for bad in (head, src + "main()\n", src + "x = 1\n", head + "\nmain()\n" + SV.CALL):
        with pytest.raises(ValueError):
            SV.body(bad)


def test_the_launcher_is_the_frozen_one_with_the_one_server_mount_changed():
    d = T.launcher_diff()
    assert len(d) == 1 and "m10_tr_serve.py:/m0/serve_m1b2.py:ro" in d[0][1] and "scale001_serve_m3.py:/m0/scale001_serve_m3.py:ro" in d[0][1]
    assert T.B.sha(T.LAUNCHER) == T.LAUNCHER_SHA256 and T.B.sha(T.FROZEN_LAUNCHER) == "a951ac48713fd72347117cc034f1877cd34b99c374ab336c15ddeae2ebb34038"
    assert "/priv" in d[0][1] and "evalcheck" not in T.LAUNCHER.read_text()       # the trusted record goes to the privileged mount, nowhere else


# ------------------------------------------------------------------ constructed records for the label and the consistency check
def header(model="10040", seed=16000, extra=()):
    v = MODELS[model]
    return {"kind": "header", "task": "open_laptop", "seed": seed,
            "articulations": [{"name": NAME, "dof": 1, "joints": [v["joint"]], "limits": [list(v["limit_rad"])], "links": ["base", "lid"]}, *extra],
            "cameras": {c: {"intrinsic": [1.0] * 9, "width": 320, "height": 240} for c in ("left_camera", "right_camera", "head_camera")}}


def episode(model="10040", arm="left", angles=None, acting=None, other=None, contact=True, success=None, seed=16000):
    """(hdr, rows, ehdr, erows): a privileged record and the adapter's record that agree. angles: fraction of the range per row."""
    lo, hi = MODELS[model]["limit_rad"]
    fr = [0.2, 0.25, 0.3] if angles is None else angles
    q = [round(lo + (hi - lo) * f, 6) for f in fr]
    n = len(q)
    acting, other = acting or [0.5] * n, other or [0.6] * n
    succ = [None] + [False] * (n - 1) if success is None else success
    quat = LEFT_Q if arm == "left" else RIGHT_Q
    hdr = header(model, seed)
    rows = [{"step": k, "articulations": {NAME: {"qpos": [q[k]], "root": [0.0, 0.0, 0.75, *[round(v, 6) for v in quat]]}},
             "contacts": [["left_link7", "lid"]] if contact and k else [], "is_success": succ[k]} for k in range(n)]
    o = "right" if arm == "left" else "left"
    ehdr = {"kind": "header", "trusted": True, "task": "open_laptop", "seed": seed, "arm": arm, "face_prod": SV.face_prod(quat), "root_quat_wxyz": quat}
    erows = [{"step": k, "arm_now": arm, "q": q[k], "lower": lo, "upper": hi, f"d_{arm}": acting[k], f"d_{o}": other[k], "is_success": succ[k]} for k in range(n)]
    return hdr, rows, ehdr, erows


def won(model="10040", arm="left"):
    return episode(model, arm, angles=[0.2, 0.3, 0.41], acting=[0.5, 0.05, 0.05], success=[None, False, True])


def lab(ep, official=False, instr="same"):
    return T.label(*ep, official, ep[2]["arm"] if instr == "same" and ep[2] else instr, MODELS)


@pytest.mark.parametrize("model", sorted(MODELS))
def test_the_lid_joint_is_selected_in_every_known_model_and_the_threshold_is_the_official_one(model):
    L, why = T.lid(header(model), MODELS)
    lo, hi = MODELS[model]["limit_rad"]
    assert why is None and L["model"] == model and L["joint"] == MODELS[model]["joint"] and L["index"] == 0
    assert L["threshold"] == lo + (hi - lo) * 0.4 and MODELS[model]["type"] == "revolute" and len(MODELS[model]["urdf_sha256"]) == 64
    nested = header(model)
    nested["articulations"][0]["limits"] = [[list(MODELS[model]["limit_rad"])]]     # the encoding with one more level is read the same way
    assert T.lid(nested, MODELS)[0]["model"] == model


def test_an_unknown_or_ambiguous_lid_gives_no_label():
    h = header()
    h["articulations"][0]["limits"] = [[-1.0, 1.0]]
    assert T.lid(h, MODELS)[0] is None and "known laptop model" in T.lid(h, MODELS)[1]
    h = header()
    h["articulations"][0]["joints"] = ["joint_7"]
    assert T.lid(h, MODELS)[0] is None
    twin = dict(header()["articulations"][0], name="second")
    assert "ambiguous" in T.lid(header(extra=(twin,)), MODELS)[1]
    for bad in (None, [], {}, {"articulations": "x"}, {"articulations": [{"joints": 3}]}):
        assert T.lid(bad, MODELS)[0] is None
    assert T.label(None, [], None, [], False, None, MODELS)["label_ok"] is False
    hdr, rows, ehdr, erows = episode()
    rows[1]["articulations"][NAME]["qpos"] = [float("nan")]
    assert T.label(hdr, rows, ehdr, erows, False, "left", MODELS)["why"] == "a row has no finite lid angle"


def test_threshold_boundaries_are_undecidable_not_guessed():
    assert T.above(1.0 + 1e-5, 1.0) is True and T.above(1.0 - 1e-5, 1.0) is False and T.above(1.0 + 1e-7, 1.0) is None and T.above(None, 1.0) is None
    assert T.near(0.09) is True and T.near(0.11) is False and T.near(0.1) is None and T.near(None) is None
    assert T._and(True, None) is None and T._and(False, None) is False and T._and(True, True) is True


@pytest.mark.parametrize("arm", ["left", "right"])
def test_a_valid_completion_is_consistent_for_either_acting_arm(arm):
    r = lab(won(arm=arm), official=True)
    assert r["label_ok"] and r["evaluator_state"] == "ok" and r["class"] == "success" and r["arm"] == arm and r["disagreement"] is None
    assert r["joint_ever_open"] and r["first_open_row"] == 2 and r["notes"] == []


def test_failure_classes_and_the_reported_disagreements():
    assert lab(episode(contact=False))["class"] == "no_contact"
    assert lab(episode(angles=[0.2, 0.201, 0.2]))["class"] == "contact_without_lid_movement"
    r = lab(episode())
    assert r["class"] == "partial_opening" and r["evaluator_state"] == "ok" and r["disagreement"] is None and 0 < r["progress"] < 1
    away = lab(episode(angles=[0.2, 0.45, 0.5]))                                    # the lid passes the joint criterion, the acting hand is not there
    assert away["class"] == "opened_hand_away" and away["evaluator_state"] == "ok" and away["disagreement"] == "joint_open_acting_hand_away"
    other = lab(episode(angles=[0.2, 0.45, 0.5], other=[0.6, 0.05, 0.05]))          # the other hand is: reported apart, still an official failure
    assert other["disagreement"] == "joint_open_other_hand_at_lid" and other["evaluator_state"] == "ok"


@pytest.mark.parametrize("case", ["no_file", "no_arm", "short", "error_row", "no_distance", "no_pose"])
def test_missing_evaluator_state_is_reported_and_never_read_as_a_failure_of_the_policy(case):
    hdr, rows, ehdr, erows = episode()
    if case == "no_file":
        ehdr, erows = None, []
    elif case == "no_arm":
        ehdr = {**ehdr, "arm": None}
    elif case == "short":
        erows = erows[:-1]
    elif case == "error_row":
        erows[1] = {"step": 1, "error": "ValueError: gone"}
    elif case == "no_distance":
        del erows[2]["d_right"]
    else:
        del rows[0]["articulations"][NAME]["root"]
    r = T.label(hdr, rows, ehdr, erows, False, "left", MODELS)
    assert r["label_ok"] and r["evaluator_state"] == "missing_state" and r["evaluator_why"] and r["arm"] is None
    assert T.gates(20, [{"seed": 16000, "status": "official_failure", **r, "observations_missing": None}])["G2_evaluator_state_and_label"] is False


@pytest.mark.parametrize("case", ["arm_changed", "rule", "priv_pose", "instruction", "joint", "limit", "flag", "early_flag", "client", "replica_true", "replica_false",
                                  "success_below", "other_seed"])
def test_inconsistent_evaluator_state_is_caught(case):
    official = case in ("client", "success_below")
    hdr, rows, ehdr, erows = episode() if case != "success_below" else won()
    instr = "left"
    if case == "arm_changed":
        erows[2]["arm_now"] = "right"
    elif case == "rule":
        ehdr["root_quat_wxyz"] = RIGHT_Q
    elif case == "priv_pose":
        for r in rows:
            r["articulations"][NAME]["root"][3:7] = RIGHT_Q
    elif case == "instruction":
        instr = "right"
    elif case == "joint":
        erows[1]["q"] += 0.001
    elif case == "limit":
        for e in erows:
            e["upper"] += 0.01
    elif case == "flag":
        erows[2]["is_success"] = True
    elif case == "early_flag":
        rows[1]["is_success"] = erows[1]["is_success"] = True
    elif case == "replica_true":                                                   # the recomputed check holds, the flag does not
        hdr, rows, ehdr, erows = episode(angles=[0.2, 0.3, 0.45], acting=[0.5, 0.05, 0.05])
    elif case == "replica_false":                                                  # the flag holds far from the joint criterion
        hdr, rows, ehdr, erows = episode(angles=[0.2, 0.25, 0.3], success=[None, False, True])
        official = True
    elif case == "success_below":
        rows[2]["articulations"][NAME]["qpos"] = [rows[2]["articulations"][NAME]["qpos"][0] - 0.5]
    elif case == "other_seed":
        ehdr["seed"] = 16001
    r = T.label(hdr, rows, ehdr, erows, official, instr, MODELS)
    assert r["evaluator_state"] == "inconsistent_state" and r["evaluator_why"], case


def test_a_success_latched_inside_the_last_step_and_a_near_symmetric_scene_are_notes():
    hdr, rows, ehdr, erows = won()
    erows[2]["d_left"] = 0.12                                                      # the hand moved on within the step that latched success
    r = T.label(hdr, rows, ehdr, erows, True, "left", MODELS)
    assert r["evaluator_state"] == "ok" and r["notes"] == ["success latched inside the last step"]
    q = [0.7071068, 0.0, 0.0, 0.7071067]                                           # turned by less than the record's rounding can show
    hdr, rows, ehdr, erows = episode()
    ehdr.update(root_quat_wxyz=q, arm=SV.acting_arm(q)[0])
    for x, e in zip(rows, erows):
        x["articulations"][NAME]["root"][3:7] = [round(v, 6) for v in q]
        e.update(arm_now=ehdr["arm"])
    r = T.label(hdr, rows, ehdr, erows, False, None, MODELS)
    assert r["evaluator_state"] == "ok" and len(r["notes"]) == 2 and "near-symmetric" in r["notes"][0] and "no arm" in r["notes"][1]


# ------------------------------------------------------------------ gates
def eps(successes, kinds, extra=()):
    out = [{"seed": 16000 + i, "status": "official_success", **lab(won(arm="left" if i % 2 else "right", model=sorted(MODELS)[i % 11]), official=True), "observations_missing": None}
           for i in range(successes)]
    make = {"partial_opening": lambda: episode(), "contact_without_lid_movement": lambda: episode(angles=[0.2, 0.201, 0.2]), "no_contact": lambda: episode(contact=False),
            "opened_hand_away": lambda: episode(angles=[0.2, 0.45, 0.5])}
    out += [{"seed": 16000 + successes + i, "status": "official_failure", **lab(make[k]()), "observations_missing": None} for i, k in enumerate(kinds)]
    return out + list(extra)


def test_go_needs_a_gap_at_the_object_and_cases_to_preserve():
    g = T.gates(20, eps(8, ["partial_opening"] * 6 + ["contact_without_lid_movement"] * 4 + ["no_contact"] * 2))
    assert g["go"] and g["official"] == 20 and g["at_object_failures"] == 10 and g["unsuitable_because"] == []
    assert g["by_acting_arm"]["left"]["success"] == 4 and g["by_acting_arm"]["right"]["success"] == 4 and sum(v["success"] + v["failure"] for v in g["by_laptop_model"].values()) == 20
    assert g["evaluator_states"] == {"ok": 20, "missing_state": 0, "inconsistent_state": 0}


@pytest.mark.parametrize("successes,kinds,reason", [
    (17, ["partial_opening"] * 3, "no gap"),
    (2, ["partial_opening"] * 18, "preservation"),
    (10, ["no_contact"] * 8 + ["partial_opening"] * 2, "not at the object"),
    (10, ["opened_hand_away"] * 6 + ["partial_opening"] * 4, "hand-distance term")])
def test_conditions_under_which_the_task_is_unsuitable(successes, kinds, reason):
    g = T.gates(20, eps(successes, kinds))
    assert g["go"] is False and g["G1_evaluator_compatibility"] and g["G2_evaluator_state_and_label"] and any(reason in w for w in g["unsuitable_because"])


def test_missing_episodes_are_not_failures_and_one_inconsistent_episode_stops_the_gate():
    extra = [{"seed": 16018, "status": "interrupted"}, {"seed": 16019, "status": "no_instruction"}]
    g = T.gates(19, eps(8, ["partial_opening"] * 10, extra))
    assert g["go"] and g["official_failures"] == 10 and g["missing_not_failures"]["interrupted"] == 1 and g["missing_not_failures"]["no_instruction"] == 1
    assert T.gates(17, eps(8, ["partial_opening"] * 9))["G1_evaluator_compatibility"] is False
    bad = eps(8, ["partial_opening"] * 12)
    hdr, rows, ehdr, erows = episode()
    erows[2]["arm_now"] = "right"
    bad[-1] = {"seed": 16019, "status": "official_failure", **T.label(hdr, rows, ehdr, erows, False, "left", MODELS), "observations_missing": None}
    g = T.gates(20, bad)
    assert g["go"] is False and g["G2_evaluator_state_and_label"] is False and g["evaluator_states"]["inconsistent_state"] == 1
    assert T.gates(20, eps(8, ["partial_opening"] * 11, [{"seed": 16019, "status": "ambiguous"}]))["G1_evaluator_compatibility"] is False


# ------------------------------------------------------------------ the frozen plan, the manifest and the run-once rule
def test_seeds_are_a_fresh_block_and_the_held_out_block_is_never_planned():
    assert T.SEEDS == list(range(16000, 16020)) and T.RESERVED == (16100, 16139)
    assert not any(T.RESERVED[0] <= s <= T.RESERVED[1] for s in T.SEEDS)
    used = [(3000, 3199), (8000, 8029), (10600, 10999), (13000, 13039), (14000, 14139), (15000, 15139), (60010, 73999)]
    assert not any(a <= s <= b for s in T.SEEDS + list(range(T.RESERVED[0], T.RESERVED[1] + 1)) for a, b in used)
    p = T.B.plans(T.SEEDS)
    assert len(p) == 20 and all(x["arm"] == "A" and x["policy_seed"] == 0 and "calling" not in x and "ts" not in x for x in p)


def test_the_manifest_binds_the_protocol_the_adapter_and_every_reused_module():
    m = T.manifest()
    assert m["stage"] == "m10_tr_t1" and m["task"] == "open_laptop" and m["seeds"] == T.SEEDS and m["reserved_never_used"] == [16100, 16139]
    for f in ("m10_tr_serve.py", "m10_tr_t1.py", "m10_mw_e0.py", "scale001_serve_m3.py", "scale001_priv_recorder_b2b.py", "scale001_m4_simguard.py", "scale001_m1b_instructions.py"):
        assert len(m["modules_sha256"][f]) == 64
    assert m["modules_sha256"]["scale001_m4_simguard.py"].startswith("d61d58e8")
    files = m["files_sha256"]
    assert files["docs/scale001/m10/transfer/run_tr.sh"] == T.LAUNCHER_SHA256 and files["docs/scale001/m10/transfer/t1/T1_PROTOCOL.md"] != "missing"
    assert files["docs/scale001/m10/transfer/t1/laptop_variants.json"] != "missing" and "door_label" not in m
    assert m["lid_label"]["success_fraction_of_range"] == 0.4 and m["lid_label"]["hand_distance_m"] == 0.1 and len(m["lid_label"]["models"]) == 11
    assert m["caps"]["api_usd"] == 0 and m["caps"]["model_requests"] == 0 and m["caps"]["baseline_launches"] == 1 and m["caps"]["episodes_max"] == 20
    assert m["gates"]["G3_min_at_object_failures"] == 5 and m["gates"]["G3_min_successes"] == 3 and m == T.manifest()


def test_no_authorization_exists_and_a_run_is_refused(tmp_path, monkeypatch):
    # T1 ran once on 2026-12-15 (user turn 119): the authorization is consumed, and the traces alone refuse a second run
    assert not T.B.AUTH.exists() and T.refusal() == "no T1 authorization from the user" and "claim" in T.B.traces() and "run record" in T.B.traces()
    monkeypatch.setattr(T.B, "AUTH", tmp_path / "a.json")
    T.B.AUTH.write_text(json.dumps({"authorized": True, "authorized_by": "user", "manifest": T.manifest()}))
    assert T.refusal() == "T1 has already run; it runs once"
    monkeypatch.setattr(T.B, "traces", lambda: [])
    T.B.AUTH.write_text(json.dumps({"authorized": True, "authorized_by": "user", "manifest": {**T.manifest(), "seeds": [1]}}))
    assert T.refusal() == "the authorization is for different files or limits"
    T.B.AUTH.write_text(json.dumps({"authorized": True, "authorized_by": "user", "manifest": T.manifest()}))
    assert T.refusal() is None
    monkeypatch.setattr(T.B, "traces", lambda: ["claim"])
    assert T.refusal() == "T1 has already run; it runs once"


def test_the_frozen_microwave_runner_is_not_changed_by_loading_the_adapter():
    import m10_mw_e0 as E
    assert E.TASK == "open_microwave" and E.SEEDS == list(range(15000, 15020)) and E.LABEL == "mw_e0" and E is not T.B
    assert E.LAUNCHER.name == "run_ts3r3.sh" and "m10_tr_serve.py" not in E.MODULES and T.B.TASK == "open_laptop"


def test_the_real_driver_configuration_is_the_laptop_baseline():
    r = subprocess.run([str(PY), "-B", "m10_tr_t1.py", "check"], cwd=ROOT, capture_output=True, text=True, timeout=300)
    d = json.loads(r.stdout)
    assert len(d["bad"]) == 1 and d["bad"][0].startswith("T1 has already run (claim, run record") and d["authorization"] == "no T1 authorization from the user"
    assert d["effective"]["task"] == d["effective"]["cfg_task"] == "open_laptop" and d["effective"]["episode_steps"] == 1200
    assert d["effective"]["launcher"].endswith("docs/scale001/m10/transfer/run_tr.sh") and d["effective"]["program"].endswith("fixtures/abstain.py")


# ------------------------------------------------------------------ the experiment-scoped library (user turn 118 C)
import m7_capability_record as CR  # noqa: E402
import m7_library_access as ACC  # noqa: E402
import m7_library_execution as LX  # noqa: E402
import m10_library as ML  # noqa: E402
import m10_tr_library as TL  # noqa: E402
import scale001_m3_coder as M3  # noqa: E402

SRC = {"cap_743f6c494ab4": ("e1/e2_run/arm_A/programs/v2.py", "e1/e2_run/experimental_capability_A_v2.json"),
       "cap_e3581c95d4d7": ("e3/e3_run/arm_A/programs/v2.py", "e3/e3_run/experimental_capability_A_v2.json"),
       "cap_94029faa8960": ("e4/e4_run/arm_B/programs/v3.py", "e4/e4_run/experimental_capability_B_v3.json")}
EXT_SKILLS = ROOT / "docs/scale001/m10/external_skills"


def test_the_library_products_are_current_and_the_m10_library_is_unchanged():
    assert all((TL.OUT / n).read_text() == t for n, t in TL.products().items())
    assert all((ML.OUT / n).read_text() == t for n, t in ML.products().items())
    mine, m10 = TL.load()["records"], ML.load()["records"]
    assert set(mine) - set(m10) == set(SRC) == set(TL.SOURCES) and all(mine[k] == m10[k] for k in m10)     # three entries added, nothing else touched
    assert not set(SRC) & set(m10)                                                                        # no other experiment sees them


@pytest.mark.parametrize("pid", sorted(SRC))
def test_each_entry_is_the_original_program_marked_experimental_and_not_qualified(pid):
    rec = TL.load()["records"][pid]
    prog, cap = (EXT_SKILLS / p for p in SRC[pid])
    h = LX.sha(prog.read_bytes())
    old = json.loads(cap.read_text())
    assert pid == "cap_" + h[:12] == old["id_by_library_naming_rule"] and h == old["sha256"] == CR.value(rec, "implementation_sha256")
    assert CR.value(rec, "source_location") == str(prog.relative_to(ROOT)) == old["source"]                # the session's own file, not a copy
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(prog)], cwd=ROOT, check=True)             # and it is the committed file
    life = CR.value(rec, "lifecycle_status")
    assert life["state"] == "unregistered" and life["registries"] == [] and CR.value(rec, "promotion_status") == "none" and CR.states(rec) == {}
    assert "experimental" in life["maturity"] and "development-evaluated" in life["maturity"] and "not held-out qualified" in life["maturity"]
    assert "experiment m10_tr" in life["execution"] and "No grant is active" in life["execution"] and "not available to any other experiment" in life["scope"]
    assert CR.value(rec, "validation_evidence")["held-out evaluation"].startswith("UNAVAILABLE")
    assert CR.value(rec, "backend_compatibility")["tested_task"] == "open_microwave only" and CR.value(rec, "provenance") == "autonomously_acquired"
    text = json.dumps(rec)
    assert " rad" not in text and "door angle" not in text and "laptop" not in text.lower()                # no privileged door state, no advice for the target task


def test_the_grant_proposal_is_exact_and_no_grant_is_active():
    g = TL.grant_proposal()
    assert g["experiment"] == "m10_tr" and g["scope"] == "sandboxed_simulation" and list(g["programs"]) == list(TL.STACKING + TL.SOURCES)
    assert g["programs"]["cap_94029faa8960"] == "94029faa8960f5499514b57cd0a46a4c60805e70997648b675bcee00ead5f585"
    assert g["programs"]["cap_e3581c95d4d7"] == "e3581c95d4d7161767553b657382830e9deab4e9b6ab5955bece834e214889b7"
    assert g["programs"]["cap_743f6c494ab4"] == "743f6c494ab446c11bc995adb8e2b8cb98269d3180c65a5e33d5578a1885269c"
    saved = json.loads((TL.OUT / "grant_proposal.json").read_text())
    assert saved["status"].startswith("PROPOSAL ONLY") and {k: v for k, v in saved.items() if k != "status"} == g
    assert LX.grant_refusal(g, "m10_tr") is not None                                                      # a proposal is not a grant
    assert sorted(str(p.relative_to(ROOT / "docs/scale001/m10/transfer")) for p in (ROOT / "docs/scale001/m10/transfer").rglob("*authorization*.json")) == ["cabinet/run/c1_authorization_consumed.json", "t1/run/t1_authorization_consumed.json"]


@pytest.mark.parametrize("pid", sorted(SRC))
def test_the_existing_execution_rule_runs_an_entry_only_under_an_exact_grant_for_this_experiment(pid):
    lib = ACC.Library(TL.load())
    code = f'RecoveryCapability = library("{pid}").RecoveryCapability\n'                                   # the stored program as it is, nothing added
    grant = {**TL.grant_proposal(), "authorized": True, "authorized_by": "user (constructed in this test; never written)"}
    text, rec = LX.compose(code, grant, "m10_tr", M3.static_check, library=lib)
    assert pid in text and "_library_['report'](RecoveryCapability)" in text and rec["programs"][0]["source"] == str((EXT_SKILLS / SRC[pid][0]).relative_to(ROOT))
    assert rec["programs"][0]["id"] == pid and rec["programs"][0]["sha256"] == grant["programs"][pid] and rec["disabled"] is False
    assert LX.compose(code, grant, "m10_tr", M3.static_check, library=lib, disabled=True)[1]["disabled"] is True
    for bad, exp in ((None, "m10_tr"), (grant, "m10_mw4"), ({**grant, "scope": "physical"}, "m10_tr"),
                     ({**grant, "programs": {**grant["programs"], pid: "0" * 64}}, "m10_tr"), ({**grant, "programs": {k: v for k, v in grant["programs"].items() if k != pid}}, "m10_tr")):
        with pytest.raises(LX.Refused):
            LX.compose(code, bad, exp, M3.static_check, library=lib)
    with pytest.raises(LX.Refused):
        LX.compose(code, grant, "m10_tr", M3.static_check, library=ACC.Library(ML.load()))                # the M10 library does not hold it


def test_the_committed_manifest_is_the_current_one_and_the_single_run_is_recorded():
    m = json.loads((T.DOCS / "manifest_t1.json").read_text())
    assert m == T.manifest()
    used = json.loads((T.DOCS / "run/t1_authorization_consumed.json").read_text())
    assert used["manifest"] == m and used["manifest_file_sha256"] == hashlib.sha256((T.DOCS / "manifest_t1.json").read_bytes()).hexdigest()
    run = json.loads((T.DOCS / "run/run_record.json").read_text())
    assert run["end"] == "complete" and run["retry"] is None and [s["step"] for s in run["steps"]] == ["tr_t1"] and not (T.B.RUNS / "tr_t1_x").exists()
    res = json.loads(T.B.RESULT.read_text())
    g = res["gates"]
    assert res["record_problem"] is None and g["official"] == 20 and g["official_successes"] == 18 and g["evaluator_states"] == {"ok": 20, "missing_state": 0, "inconsistent_state": 0}
    assert g["go"] is False and g["G3_acquisition_opportunity"] is False and g["unsuitable_because"] == ["the policy leaves no gap (too few failures)"]
