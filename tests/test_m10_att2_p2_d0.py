"""ATT2-P2 D0 (turn 153): the frozen decision rules of d0_criterion.json as implemented in d0_run.py, on synthetic data.
CPU only; no simulator, no GPU, no policy server."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
D0 = ROOT / "docs/scale001/m10/ddce/att2/p2/d0"


@pytest.fixture(scope="module")
def R():
    spec = importlib.util.spec_from_file_location("d0_run", D0 / "d0_run.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["d0_run"] = mod
    spec.loader.exec_module(mod)
    return mod


CAMS = ("agentview", "sideview", "robot0_eye_in_hand")


def _r(p=0, g=0, wrist=0):
    return {"agentview": {"pixels": p, "max_grey": g}, "sideview": {"pixels": 0, "max_grey": 0}, "robot0_eye_in_hand": {"pixels": wrist, "max_grey": 1 if wrist else 0}}


def _state(h2=(0, 0, 0), base_p=4, base_g=1, wrist_h3=0):
    return {"reached": True, "O": [_r(base_p, base_g)] + [_r()] * 19, "C": [_r()] * 5, "F": [_r(2, 1)] * 3,
            "H1": [_r(50, 3)] * 3, "H2": [_r(p, 1) for p in h2], "H3": [_r(0, 0, wrist_h3)] * 3, "H4": [_r()] * 3}


def test_img_diff_counts_pixels_grey_levels_and_the_preprocessed_input(R):
    a = np.zeros((4, 4, 3), np.uint8)
    b = a.copy()
    b[1, 2, 0], b[3, 3, 2] = 1, 2
    d = R.img_diff(a, b)
    assert d["pixels"] == 2 and d["max_grey"] == 2 and d["positions"] == [[1, 2], [3, 3]]
    assert d["pre_max_abs"] == pytest.approx(2 / 255, abs=1e-7)
    assert R.img_diff(a, a)["pixels"] == 0


def test_d3_intrinsic_only_when_probe_histories_stay_inside_the_envelope(R):
    v = R.d3_verdict({"s0": _state(h2=(4, 0, 3)), "s10": {"reached": False}})
    assert v["verdict"] == "intrinsic_only"
    assert v["per_state"]["s0"]["conditions"]["H1"]["exceeding"] == 3              # H1 is reported but does not decide


def test_d3_two_of_three_exceeding_is_a_contamination_channel(R):
    assert R.d3_verdict({"s0": _state(h2=(5, 9, 0))})["verdict"] == "contamination_channel"


def test_d3_one_of_three_exceeding_is_inconclusive(R):
    v = R.d3_verdict({"s0": _state(h2=(5, 0, 0))})
    assert v["verdict"] == "inconclusive" and "1/3" in v["why"][0]


def test_d3_the_wrist_camera_counts(R):
    assert R.d3_verdict({"s0": _state(wrist_h3=1)})["verdict"] == "contamination_channel"


def test_d3_grey_level_above_the_envelope_exceeds_even_with_few_pixels(R):
    s = _state()
    s["H4"] = [_r(1, 2)] * 3
    assert R.d3_verdict({"s0": s})["verdict"] == "contamination_channel"


def test_d3_no_state_or_a_missing_condition_is_inconclusive(R):
    assert R.d3_verdict({"s0": {"reached": False}})["verdict"] == "inconclusive"
    s = _state()
    s["H3"] = s["H3"][:2]
    assert R.d3_verdict({"s0": s})["verdict"] == "inconclusive"


def _meta(**kw):
    m = {f: f"v_{f}" for f in ("digest", "camcfg", "state", "goal", "skill", "task")}
    m.update({"call": 0, "step": 10, "seed": 5, "client_seed": 1, "client_calls": 0})
    m.update(kw)
    return m


def test_match_requires_every_field_and_no_earlier_miss(R):
    u = _meta()
    assert R.match_for_substitution("k", u, "k", _meta(), False) == (True, [])
    for f in R.META_FIELDS:
        ok, fails = R.match_for_substitution("k", u, "k", _meta(**{f: "other"}), False)
        assert not ok and fails == [f]
    assert R.match_for_substitution("k", u, "k", _meta(), True)[0] is False
    assert R.match_for_substitution("k", u, "j", _meta(), False)[1] == ["episode"]
    assert R.match_for_substitution("k", None, "k", _meta(), False)[1] == ["call absent in U1"]


class _FakeRec:
    """Rec.before on fake data: meta is given; images are tiny arrays."""


def _rec(R, mode, u1_images, metas):
    class W45:
        CAMERAS = {c: c for c in CAMS}
    r = R.Rec(mode, None, "k", None, W45, None, u1={"key": "k", "calls": metas, "images": u1_images})
    it = iter(metas)
    r.meta = lambda client, obs: dict(next(it))
    return r


def test_substitution_replaces_only_fixed_cameras_and_stops_after_a_miss(R):
    u1img = {c: [np.full((2, 2, 3), 7, np.uint8)] * 3 for c in ("agentview", "sideview")}
    metas = [_meta(call=k) for k in range(3)]
    r = _rec(R, "T", u1img, metas)
    own = {c: np.full((2, 2, 3), 8, np.uint8) for c in CAMS}
    o1 = r.before(None, {"images": own, "state": 0, "goal": 0})
    assert (o1["images"]["agentview"] == 7).all() and (o1["images"]["sideview"] == 7).all() and (o1["images"]["robot0_eye_in_hand"] == 8).all()
    assert r.calls[0]["substituted"] and r.calls[0]["native_vs_u1"]["agentview"]["pixels"] == 4
    assert (r.native["agentview"][0] == 8).all() and (r.sent["agentview"][0] == 7).all()
    r.meta = lambda client, obs: _meta(call=1, digest="different")                 # state divergence at call 1
    o2 = r.before(None, {"images": own, "state": 0, "goal": 0})
    assert not r.calls[1]["substituted"] and r.calls[1]["miss"] == ["digest"] and (o2["images"]["agentview"] == 8).all()
    r.meta = lambda client, obs: _meta(call=2)                                      # matches again, but never after a miss
    o3 = r.before(None, {"images": own, "state": 0, "goal": 0})
    assert not r.calls[2]["substituted"] and (o3["images"]["agentview"] == 8).all()


def test_u1_records_without_substituting(R):
    r = _rec(R, "U1", None, [_meta()])
    own = {c: np.full((2, 2, 3), 8, np.uint8) for c in CAMS}
    o = r.before(None, {"images": own, "state": 0, "goal": 0})
    assert o["images"] is own and "substituted" not in r.calls[0]


def _ep(steps, calls, end="complete"):
    return {"steps": steps, "calls": calls, "episode": {"end": end, "plans": [], "moves": [], "looks": {}}, "final_digest": "d"}


def test_compare_episode_finds_the_earliest_difference_by_kind(R):
    s = [("q0", "a0"), ("q1", "a1")]
    c = [{**_meta(call=0), "chunk": "c0"}]
    assert R.compare_episode(_ep(s, c), _ep(list(s), [dict(c[0])]))["identical"]
    d = R.compare_episode(_ep(s, c), _ep([s[0], ("q1", "ax")], c))
    assert not d["identical"] and d["first_step"] == 1
    d = R.compare_episode(_ep(s, c), _ep(s, [{**c[0], "chunk": "cx"}]))
    assert d["first_call"] == 0 and d["call_fields"] == ["chunk"]
    d = R.compare_episode(_ep(s, c), _ep(s[:1], c))
    assert d["first_step"] == 1
    d = R.compare_episode(_ep(s, c), _ep(s, c, end="abstain"))
    assert d["first_decision"] is not None and not d["identical"]


def test_exercise_needs_an_exact_replan_caller_followed_by_a_move(R):
    row = {"traces": [{"caller": "replan", "moves_before": 1}], "episode": {"moves": [1, 2, 3]}}
    assert R.exercise_check(row)["replanned_refusal_continued"]
    assert not R.exercise_check({"traces": [{"caller": "replan+terminal", "moves_before": 1}], "episode": {"moves": [1, 2]}})["replanned_refusal_continued"]
    assert not R.exercise_check({"traces": [{"caller": "replan", "moves_before": 2}], "episode": {"moves": [1, 2]}})["replanned_refusal_continued"]


def test_replay_window_takes_the_last_deployed_move(R):
    acts = list(range(500))
    ev = [{"event": "move", "steps": 200}, {"event": "move", "steps": 180}, {"event": "overview", "steps": 40}]
    start, w, src = R.replay_window(acts, ev)
    assert start == 500 - 40 - 180 and w == acts[280:280 + R.REPLAY_STEPS] and src == "last deployed move"
    start, w, src = R.replay_window(acts[:100], [])
    assert start == 0 and len(w) == 100 and src == "last recorded actions"


def test_criterion_and_code_agree_on_the_frozen_constants(R):
    c = json.loads((D0 / "d0_criterion.json").read_text())
    assert tuple(c["substitution"]["fixed_cameras"]) == R.FIXED == ("agentview", "sideview")
    assert c["substitution"]["never_substituted"] == ["robot0_eye_in_hand"]
    assert (R.N_O, R.N_C, R.N_F, R.N_H) == (20, 5, 3, 3)
    assert R.PART1_KEYS == (0, 10) and R.PILOT_KEYS == (10, 0)


def test_no_worker_starts_without_a_go(R, tmp_path, monkeypatch):
    monkeypatch.setattr(R, "GO", tmp_path / "GO_d0.json")
    assert not R.go_check(worker=True)["ok"]
    g = {"experiment": "ATT2-P2-D0", "frozen_sha256_file_sha256": R.RUN.sha(R.ATT2 / "p2_frozen.sha256"), "sha256": R.impl_hashes(), "hard_cap_gpu_worker_hours": 0.6}
    (tmp_path / "GO_d0.json").write_text(json.dumps(g))
    monkeypatch.setattr(R, "OUT", tmp_path / "out")
    v = R.go_check()
    assert not v["ok"] and v["why"] == ["no valid hard cap"]                      # above the authorized 0.5 h
    g["hard_cap_gpu_worker_hours"] = 0.5
    (tmp_path / "GO_d0.json").write_text(json.dumps(g))
    assert R.go_check()["ok"]
    assert not R.go_check(worker=True)["ok"]                                       # no launch in progress


def test_load_u1_keeps_every_camera_and_the_call_records(R, tmp_path):
    (tmp_path / "U1.jsonl").write_text(json.dumps({"key": "a@clean", "rec": {"calls": [_meta()]}}) + "\n")
    np.savez_compressed(tmp_path / "U1__a_clean.npz", qpos=np.zeros((1, 2)), **{f"native_{c}": np.zeros((1, 2, 2, 3), np.uint8) for c in CAMS},
                        **{f"sent_{c}": np.zeros((1, 2, 2, 3), np.uint8) for c in CAMS})
    u = R.load_u1(tmp_path, "a@clean")
    assert sorted(u["images"]) == sorted(CAMS) and u["calls"] == [_meta()] and u["key"] == "a@clean"
