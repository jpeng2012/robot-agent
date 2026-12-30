"""c1_act8 (user turn 39): the observation-only program, the runner's refusals, the seed split and the private scorer. CPU only."""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_act as A  # noqa: E402
import m10_c1 as C  # noqa: E402

POLICY_PY = ROOT.parent / "external/scale001/policy-venv/bin/python"


def policy(code, tmp_path):
    out = tmp_path / "r.json"
    p = subprocess.run([str(POLICY_PY), "-B", "-c", f"import sys, json; sys.path[:0] = [{str(A.DOCS)!r}, {str(ROOT)!r}]\n{code}\njson.dump(R, open({str(out)!r}, 'w'), default=float)"], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(out.read_text())


PROGRAM = """
import numpy as np, act_obs as P
def play(force=lambda k: 1.0, shift=lambda k: 0.0):
    c = P.RecoveryCapability(); c.reset('', []); pos = np.array([.5, -.1, .3]); yaw = 0.0; rows, outs = [], []
    for k in range(12):
        b = P.W_FROM_B.T @ (pos + [shift(k), 0, 0])
        o = c.step({'wrench': np.array([0, 0, force(k), 0, 0, 0]), 'eef_pose': np.r_[b, 0, 0, 0]}, {})
        outs.append([o['status'], o['evidence'], pos.tolist(), yaw])
        if o['status'] != 'continue': break
        rows.append(o['actions'])
        for r in o['actions']: pos = pos + r[:3]; yaw += r[5]
    return rows, outs
"""


def test_the_program_takes_ten_observations_never_goes_below_the_start_and_fits_every_host_limit(tmp_path):
    rows, outs = policy(PROGRAM + "R = play()", tmp_path)
    assert len(outs) == 10 and outs[-1][0] == "completed" and all(o[0] == "continue" for o in outs[:-1])
    z0 = outs[0][2][2]
    assert all(abs(o[2][2] - z0 - .010) < 1e-9 for o in outs[1:])                       # lifted once, never lowered
    assert [round(math.degrees(o[3])) for o in outs] == [0, 0, 0, 0, 0, 15, 30, -15, -30, 0]
    for ch in rows:
        assert C.IN.validate_chunk(ch, 120, 300.0) == []
        assert all(r[3] == r[4] == 0 and r[7] <= C.SOFT_FORCE_CAP_N for r in ch) and ch[-1][:6] == [0] * 6 and ch[-1][6] >= 1.0
    assert sum(r[6] for ch in rows for r in ch) < 120
    score = (A.DOCS / "score.py").read_text()
    assert "TURNS = (0, 0, 0, 0, 0, 15, 30, -15, -30, 0)" in score


@pytest.mark.parametrize("kw", ["force=lambda k: 1.0 + 4.0 * (k == 3)", "shift=lambda k: .01 * (k == 3)"])
def test_the_program_stops_on_a_force_rise_or_a_wrong_place(tmp_path, kw):
    rows, outs = policy(PROGRAM + f"R = play({kw})", tmp_path)
    assert len(outs) == 4 and outs[-1][0] == "failed" and "stopped" in outs[-1][1] and len(rows) == 3


def test_the_runner_refuses_without_authorization(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "AUTH", tmp_path / "none.json")
    with pytest.raises(SystemExit, match="nothing was run"):
        A.run()
    assert "c1_act8" not in C.STAGES


def test_an_authorization_must_match_every_cap_and_hash():
    a = {**A.CAPS, "stage": A.STAGE, "run": A.RUN, "partition": A.PARTITION, "part": "exploratory", "manifest": A.manifest(), "authorized": True, "authorized_by": "user (cpu test)"}
    assert A.refusal(a) == []
    for k, v in (("simulator_runs_cap", 8), ("gpu_h_cap", 1.8), ("part", "confirmation"), ("api_usd_cap", 1.0), ("run", "x"), ("authorized", "yes"), ("authorized_by", "agent"), ("manifest", {})):
        assert A.refusal({**a, k: v}), k


def test_the_stage_settings_hold_ten_observations_and_are_undone_afterwards():
    before = C.TRACE_LIMITS, C.TRACE_DIR_EPISODE_BYTES, C.STORAGE
    with A.limits():
        assert C.TRACE_LIMITS["keyframe_observations"] == list(range(10)) and C.TRACE_LIMITS["episode_bytes"] > 10 * 3 * 240 * 320 * 3 + 100_000
        assert C.STORAGE["episode_worst_bytes"] == A.EPISODE_HARD and A.STAGE in C.STAGES
    assert (C.TRACE_LIMITS, C.TRACE_DIR_EPISODE_BYTES, C.STORAGE) == before and A.STAGE not in C.STAGES


def test_seeds_are_fresh_practice_seeds_split_into_two_separate_parts():
    s = json.loads(A.SEEDS.read_text())
    e, c = set(s["exploratory"]), set(s["confirmation"])
    assert len(e) == len(c) == 4 and not e & c and set(s["order"]) == e | c and all(70000 <= x < 71000 for x in e | c)
    t = set(s["predicted_tilted"])
    assert len(t & e) == len(t & c) == 2
    served = {x for p in C.PROTOCOLS.values() if p.exists() for v in json.loads(p.read_text())["partitions"].values() for x in v["seeds"]}
    assert not (e | c) & served
    assert json.loads(A.PROTOCOL.read_text()) == A.protocol_doc()


def test_fake_exploratory_episodes_keep_every_image_and_merge_for_the_scorer(tmp_path):
    for k in range(2):
        out = A.execute(tmp_path / f"e{k + 1}", "cpu test", k, episode="fake")
        assert A.violations(tmp_path / f"e{k + 1}", out) == []
    m = A.merge(tmp_path, 2)
    n = policy(f"import numpy as np; R = [len(np.load(p).files) for p in {[str(p) for p in sorted((m / 'traces/c1_act8_base').glob('*.frames.npz'))]!r}]", tmp_path)
    assert n == [30, 30]
    assert [r["item"] for r in json.loads((m / "records/c1_act8_base.json").read_text())["items"]] == ["e1", "e2"]


def test_only_exploratory_seeds_can_be_served():
    s = json.loads(A.SEEDS.read_text())
    got = [A.episode_protocol(k)["partitions"][A.PARTITION]["seeds"] for k in range(A.EPISODES)]
    assert got == [[x] for x in s["exploratory"]]
    with pytest.raises(IndexError):
        A.episode_protocol(4)
    assert A.CAPS["simulator_runs_cap"] == 4 and A.CAPS["gpu_h_cap"] == 0.9 and A.CAPS["storage_bytes_cap"] < 94_300_000


def test_the_run_ends_at_the_first_violation(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "refusal", lambda a: [])
    monkeypatch.setattr(C, "certificate_refusal", lambda: [])
    monkeypatch.setattr(C, "OUT", tmp_path)
    monkeypatch.setattr(C, "_project", lambda: None)
    monkeypatch.setattr(A, "AUTH", tmp_path / "a.json")
    (tmp_path / "a.json").write_text('{"authorized_by": "user (cpu test)"}')
    calls = []

    def fake(d, who, k, project=None):
        calls.append(k)
        return {"halt": "x" if k == 1 else None, "stopped": "all episodes ran", "episodes_scored": 1, "meter_total": {}, "wall_s": 1}
    monkeypatch.setattr(A, "execute", fake)
    monkeypatch.setattr(A, "violations", lambda d, out: ["host halt"] if out["halt"] else [])
    monkeypatch.setattr(A, "merge", lambda root, n: None)
    assert A.run()["stopped"] == "host halt" and calls == [0, 1]


def test_violations_catch_a_short_trace_and_a_stopped_program(tmp_path):
    (tmp_path / f"records").mkdir()
    (tmp_path / f"traces/{A.LABEL}").mkdir(parents=True)
    good = {"observations": 10, "dropped": [], "recorder_fault": None, "decisions": [{"status": "completed", "evidence": ""}], "chunks": [{"status": "completed"}]}
    out = {"halt": None, "stopped": "all episodes ran", "episodes_scored": 1}

    def v(trace=None, official=None):
        (tmp_path / f"records/{A.LABEL}.json").write_text(json.dumps({"items": [{"item": "x", "official": official or {"success": False, "metrics": {"arm_collision_s": 0.0}}}]}))
        (tmp_path / f"traces/{A.LABEL}/x.json").write_text(json.dumps({**good, **(trace or {})}))
        return A.violations(tmp_path, out)
    assert v() == []
    for tr in ({"observations": 9}, {"dropped": ["x"]}, {"decisions": [{"status": "failed", "evidence": "force"}]}, {"chunks": [{"status": "failed"}]}):
        assert v(tr)
    assert v(official={"success": False, "metrics": {"arm_collision_s": 0.1}}) and v(official={"success": True, "metrics": {}})


SYN = """
import math, numpy as np, score as S
def ep(bias, h0=90.0, slip=0):
    Rs = []
    for t in S.TURNS:
        a = math.radians(h0 + t); x = np.array([math.cos(a), math.sin(a), 0]); z = np.array([0, 0, -1.]); Rs.append(np.c_[x, np.cross(z, x), z])
    q = np.array([math.sin(math.radians(3)), 0, -math.cos(math.radians(3))]); T = [R @ q for R in Rs]; ax = []
    for R, t in zip(Rs, T):
        v = t + np.r_[np.radians(bias(R)), 0]; ax.append(v / np.linalg.norm(v))
    return S.episode_metrics(ax, T, Rs, T, [.8] * 10)
"""


def test_turning_separates_a_fixed_bias_but_not_one_that_turns_with_the_hand(tmp_path):
    w, h, z = policy(SYN + "R = [ep(b)['estimate_error'] for b in (lambda R: [0, 1.2], lambda R: (R @ [1., 0, 0])[:2], lambda R: [0, 0])]", tmp_path)
    assert w["same heading, average"] > 1.1 and w["same heading, joint"] > 1.1 and w["turned, joint"] < .15 and w["turned, guarded"] < .15
    assert h["turned, joint"] > .9 and h["turned, average"] > .9                        # aliased: no number of turns removes it
    assert max(v for v in z.values()) < .01


def test_scorer_counts_and_the_time_ordered_join(tmp_path):
    r = policy("""import numpy as np, score as S
q = np.zeros((9, 17)); q[:, 0] = [0, 0, 1, 1, 2, 2, 1, 1, 1]
R = {'c': S.counts([(2, True), (2, False), (.1, True), (.1, False), (.7, True), (None, True)]), 'j': [i for i, _ in S.join(q, [np.array([v, 0, 0, 0, 0, 0, 0.]) for v in (0, 1, 2, 1)])]}""", tmp_path)
    assert r["c"] == {"bad_caught": "1/2", "accurate_rejected": "1/2"}
    assert r["j"] == [0, 2, 4, 6]                                                        # the second visit to place 1 is the later one


def test_confirmation_seeds_cannot_be_scored_before_the_users_acceptance(tmp_path):
    p = subprocess.run([str(POLICY_PY), "-B", str(A.DOCS / "score.py"), "confirmation"], capture_output=True, text=True, timeout=60)
    assert p.returncode != 0 and "user's written acceptance" in p.stderr


def test_the_program_holds_no_privileged_or_task_geometry():
    t = A.PROGRAM.read_text()
    assert not any(x in t for x in ("seed", "task.json", "trajectory", "fixed_pos", "qpos", "hole"))
    assert not any(x in (A.DOCS / "estimate.py").read_text().lower() for x in ("peg", "hole", "camera("))
