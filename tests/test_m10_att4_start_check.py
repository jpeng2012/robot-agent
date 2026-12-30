"""ATT4 start check and the start diagnostic, on small models and on the kinematic stand-in. CPU only: no kitchen, no physics step."""
import contextlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ATT4 = ROOT / "docs/scale001/m10/ddce/att4"
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *(str(ATT4 / x) for x in ("start_check", "p2b", "p2", "p1", "hand_model"))]
import p2_safe as SF  # noqa: E402
import p2b_bench as B  # noqa: E402
import p2b_scenes as S  # noqa: E402
import p2b_standin as Z  # noqa: E402
import start_check as C  # noqa: E402
import start_diag as D  # noqa: E402

DEV = json.loads((ATT4 / "p2b/p2b_dev.json").read_text())
XML = """<mujoco><worldbody><geom name="floor" type="plane" size="3 3 .1"/>
 <body name="robot0_link6" pos="0 0 1"><freejoint/><geom name="robot0_link6_collision" type="box" size=".05 .05 .05"/><geom name="robot0_seen" type="box" size=".5 .5 .5" contype="0" conaffinity="0"/></body>
 <body name="cab" pos="{x} 0 1"><body name="cab_door"><joint name="cab_hinge" type="hinge" axis="0 0 1"/><geom name="cab_door_g0" type="box" size=".05 .2 .2" mass="1"/></body></body>
 <body name="cube" pos="0 1 1"><freejoint/><geom name="cube_g0" type="box" size=".01 .01 .01"/></body></worldbody></mujoco>"""


def small(x):
    m = mujoco.MjModel.from_xml_string(XML.format(x=x))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d, C.Look(m, ["cab_door_g0"], {"cube": ["cube_g0"]})


@pytest.mark.parametrize("x,gap", [(0.094, -0.006), (0.12, 0.020), (0.105, 0.005)])
def test_contact_and_nearness_are_told_apart(x, gap):
    m, d, L = small(x)
    con, near = L.contacts(d), L.near(d, L.kitchen)
    assert near[0]["robot"] == "robot0_link6_collision" and near[0]["partner"] == "cab_door_g0" and abs(near[0]["dist_m"] - gap) < 1e-4
    assert bool(con) == (gap < 0)
    if con:
        c = con[0]
        assert c["robot"] == "robot0_link6_collision" and c["partner_bodies"] == ["cab_door", "cab"] and c["kind"] == "kitchen" and c["overlap"] and abs(c["depth_m"] + gap) < 1e-4 and len(c["pos_world"]) == 3
    assert C.refused({"contacts": con, "least_joint_margin_rad": 0.2}) == ([f"robot0_link6_collision touches cab_door_g0 ({-1000 * gap:.1f} mm deep)"] if gap < 0 else [])      # nearness is never judged
    assert d.time == 0.0


def test_the_fixture_and_the_state_of_its_door_are_named_and_digested():
    m, d, L = small(0.3)
    a = L.kitchen_digest(d)
    f = C.fixture(m, d, m.geom("cab_door_g0").id)
    assert f["bodies"] == ["cab_door", "cab"] and f["joints"][0]["joint"] == "cab_hinge" and f["joints"][0]["value"] == 0.0
    d.qpos[m.joint("cab_hinge").qposadr[0]] = 0.4
    mujoco.mj_forward(m, d)
    assert L.kitchen_digest(d) != a and C.fixture(m, d, m.geom("cab_door_g0").id)["joints"][0]["value"] == 0.4


def test_the_rules_are_the_deployed_ones():
    assert C.START_MARGIN_RAD == SF.START_MARGIN_RAD
    assert C.refused({"contacts": [], "least_joint_margin_rad": 0.0799}) and C.refused({"contacts": [], "least_joint_margin_rad": float("nan")}) and not C.refused({"contacts": [], "least_joint_margin_rad": 0.0801})
    assert not C.refused({"contacts": [{"kind": "other", "robot": "a", "partner": "floor", "depth_m": 1.0}], "least_joint_margin_rad": 1.0})      # as in the monitor


@pytest.fixture
def bench(monkeypatch, tmp_path):
    monkeypatch.setattr(B, "selected", lambda: DEV["scenes"])
    monkeypatch.setattr(D, "OUT", tmp_path / "out")
    monkeypatch.setattr(B, "OUT", tmp_path / "none")
    steps = []
    monkeypatch.setattr(Z.Ghost, "step", lambda self, a: steps.append(1))
    with Z.standin(monkeypatch):
        yield steps


def test_every_registered_start_is_looked_at_and_no_step_is_made(bench, monkeypatch):
    D.OUT.mkdir()
    with pytest.raises(SystemExit) as x:
        D.worker(gate=lambda worker: [])
    rows = [json.loads(v) for v in (D.OUT / "starts.jsonl").read_text().splitlines()]
    assert x.value.code == 0 and bench == [] and rows[-1] == {"end": True, "errors": 0} and len(rows) == 27
    seeds = {q["scene"]["seed"] for q in DEV["scenes"]}
    assert {r["seed"] for r in rows[:-1]} == seeds and len(seeds) == 16 and sum(not r["alone"] for r in rows[:-1]) == 8
    for r in rows[:-1]:
        assert r["frozen_setup_accepts"] and r["monitor"] is None and r["frozen_setup"]["why"] is None and r["steps_asked_for_and_refused"]["refused"] == (2 if "after" in r["configuration"] else 1) and r["qvel_arm_max"] == 0.0 and r["time_s"] == 0.0
        assert not r["refused_by_start_check"] and len(r["q_rad"]) == 7 and (D.OUT / "models" / r["model_file"]).exists()
        assert np.linalg.norm(np.array(r["eef_pos_skill"]) - r["frames"]["start"]["pos"]) < SF.POSE_TOL[0]
    a, again, after = (next(r for r in rows if r.get("configuration") == n) for n in (rows[-3]["configuration"].rsplit("|", 1)[0], rows[-3]["configuration"], rows[-2]["configuration"]))
    assert a["state_hash"] == again["state_hash"] == after["state_hash"]


def test_a_start_that_touches_the_kitchen_is_named_before_any_step(bench, monkeypatch):
    real = Z.Ghost.reset

    def reset(self):
        real(self)
        m = self.sim.model._model
        m.geom_pos[m.geom("counter_main_g0").id] = [1.09, -0.275, 0.25]     # the counter stands in the arm (its place is relative to its body)
        m.geom_size[m.geom("counter_main_g0").id] = [0.1, 0.1, 0.1]
        m.geom_rbound[m.geom("counter_main_g0").id] = 0.2
        m.geom_aabb[m.geom("counter_main_g0").id] = [0, 0, 0, 0.1, 0.1, 0.1]
        m.geom_sameframe[m.geom("counter_main_g0").id] = 0                  # its own place counts from now on
        self.sim.forward()
    monkeypatch.setattr(Z.Ghost, "reset", reset)
    r = D.one(*D.configurations()[0], lambda m, d, name: "x")
    assert not r["frozen_setup_accepts"] and "kitchen" in r["frozen_setup"]["why"] and r["monitor"] == "robot contact with the kitchen" and bench == [] and r["steps_asked_for_and_refused"]["refused"] == 0
    assert r["refused_by_start_check"] and {c["partner"] for c in r["contacts"] if c["kind"] == "kitchen"} == {"counter_main_g0"} and r["fixtures"][0]["geom"] == "counter_main_g0"


def test_it_runs_only_under_its_own_record_and_once(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "GO", tmp_path / "go.json")
    monkeypatch.setattr(D, "OUT", tmp_path / "out")
    assert D.check() == ["no authorization record"]
    D.GO.write_text(json.dumps(D.template()))
    assert D.check() == [] and D.check(worker=True)
    for k, v in (("experiment", "ATT4-P2B"), ("hard_cap_gpu_worker_hours", 0.3), ("workers", 2), ("api_usd", 1), ("sha256", {}), ("frozen_list_sha256", "x")):
        D.GO.write_text(json.dumps({**D.template(), k: v}))
        assert D.check(), k
    D.GO.write_text((ATT4 / "p2b/GO_att4_p2b.json").read_text())
    assert D.check()
    D.GO.write_text(json.dumps(D.template()))
    D.OUT.mkdir()
    (D.OUT / "RUN.json").write_text("{}")
    assert D.check() and D.check(worker=True) == []
    with pytest.raises(SystemExit):
        D.launch()


# ------------------------------------------------------------------ the permanent check, and what the diagnostic found
import start_preflight as P  # noqa: E402

FOUND = [r | {"wanted_pos": r["frames"]["start"]["pos"]} for r in map(json.loads, (ATT4 / "start_check/evidence/starts.jsonl").read_text().splitlines()) if "configuration" in r]
USED = [r["configuration"] for r in FOUND if r["configuration"].count("|") == 1]


def test_before_attempt_1_it_would_have_named_the_one_start_that_touches():
    out = P.verdict([r for r in FOUND if r["configuration"] in USED], USED)
    assert len(USED) == 24 and out and all(x.startswith("760003|alone: ") for x in out) and any("robot0_link6_collision touches cab_main_main_group_right_door_handle_g1 (10.0 mm deep)" in x for x in out)
    assert P.verdict([r for r in FOUND if r["configuration"] in USED], [x for x in USED if x != "760003|alone"]) == []
    assert P.PLACE_TOL_M == SF.POSE_TOL[0]


@pytest.mark.parametrize("change,words", [(lambda r: r.pop("contacts"), "cannot be read"), (lambda r: r.update(error="x"), "not looked at"), (lambda r: r.update(least_joint_margin_rad=0.07), "joint limit"), (lambda r: r.update(wanted_pos=[0, 0, 0]), "registered start"),
                                          (lambda r: r["steps_asked_for_and_refused"].update(env_step_refused=1), "static"), (lambda r: r.update(monitor="base drift"), "refuses it"), (lambda r: r.update(eef_pos_skill=[float("nan")] * 3), "registered start")])
def test_anything_missing_or_wrong_keeps_the_run_from_starting(change, words):
    r = json.loads(json.dumps(FOUND[0]))
    assert P.verdict([r], [r["configuration"]]) == []
    change(r)
    assert any(words in x for x in P.verdict([r], [r["configuration"]]))
    assert P.verdict([], [r["configuration"]]) and P.verdict([FOUND[0], FOUND[0]], [r["configuration"]])


def test_the_three_looks_at_the_refused_start_agree_with_attempt_1():
    x = [r for r in FOUND if r["seed"] == 760003]
    row = next(r for r in map(json.loads, (ATT4 / "p2b/evidence_p2b/w00.jsonl").read_text().splitlines()) if r.get("seed") == 760003)
    assert len(x) == 3 and {r["state_hash"] for r in x} == {row["reset_hash"]} and len({json.dumps(r["contacts"]) for r in x}) == 1


def test_a_worker_can_note_the_first_contacts_and_a_failed_look_harms_nothing(bench):
    B.register(DEV["scenes"][0]["scene"].get("pocket_m"))
    sim = B.sim_class()([S.TARGET])
    r = P.seen(sim)
    assert set(P.KEEP) <= set(r) and isinstance(r["contacts"], list) and "error" in P.seen(object()) and bench == []


def test_correction_a_has_no_posture_and_correction_b_changes_one_start_only():
    x = json.loads((ATT4 / "start_check/start_alternatives.json").read_text())
    assert [s for s, f in x["family"].items() if not f["accepted_as_it_is"]] == ["760003"] == list(x["rule_B"]) and x["family"]["760003"]["rule_A"] is None and x["family"]["760003"]["without_contact"] == 0
    assert x["branches"]["760003"]["without_contact_and_margin"] == 0 and all(f["rule_A"]["length_rad"] == 0 for s, f in x["family"].items() if s != "760003")
    assert all(list(v) == ["760003"] for v in x["cross"].values()) and len(x["cross"]) == 16 and x["kitchens"]["cabinets_and_counters_differ_by_m"] == 0
    assert x["rule_B"]["760003"]["free_by_20_mm_from_mm"] == 40
