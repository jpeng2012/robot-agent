"""F040: perception boundary, uncertainty model and selection outcomes (numpy only; the simulator side is covered by the leak check)."""
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f039_bench as B  # noqa: E402
import v2_f040_bench as F  # noqa: E402
import v2_f040_study as S  # noqa: E402


def _est(level="L2", obj="bar", seed=1, real=0, i=0, pos=(0.1, -0.1, 0.82), yaw=0.3, **kw):
    return F.proxy_estimate(pos, yaw, obj, level, seed, real, i, 1.0, **kw)


def test_levels_are_ordered_and_zero_level_is_exact():
    s = list(F.LEVELS.values())
    assert s[0] == (0.0, 0.0) and all(a[0] < b[0] and a[1] < b[1] for a, b in zip(s, s[1:]))
    e = _est("L0")
    assert e.pos == (0.1, -0.1, 0.82) and e.yaw == 0.3 and e.sigma_xy == 0 and e.valid and e.source == "proxy:L0"


def test_noise_is_truncated_paired_across_levels_and_independent_across_observations():
    for seed in range(200):
        u = F.unit_noise(seed, 0, 0)
        assert np.abs(u).max() <= F.TRUNC
    a, b = _est("L1"), _est("L3")
    ea, eb = np.array(a.pos[:2]) - [0.1, -0.1], np.array(b.pos[:2]) - [0.1, -0.1]
    assert np.allclose(eb, ea * (F.LEVELS["L3"][0] / F.LEVELS["L1"][0]))          # the same realization, scaled
    assert _est("L2").pos == _est("L2").pos and _est("L2", i=1).pos != _est("L2").pos and _est("L2", real=1).pos != _est("L2").pos
    assert _est("L2", on_table_z=0.82).pos[2] == 0.82                             # resting height from geometry: no noise
    assert _est("L2", reported_scale=0.5).sigma_xy == pytest.approx(0.0025) and _est("L2", reported_scale=0.5).pos == _est("L2").pos


def test_fuse_weights_by_inverse_variance_and_handles_zero_sigma():
    a, b = _est("L2", i=0), _est("L2", i=1)
    f = F.fuse([a, b])
    assert np.allclose(f.pos, (np.array(a.pos) + np.array(b.pos)) / 2) and f.sigma_xy == pytest.approx(a.sigma_xy / np.sqrt(2)) and f.n_obs == 2
    g = F.fuse([f, _est("L2", i=2)])
    assert g.sigma_xy == pytest.approx(a.sigma_xy / np.sqrt(3)) and g.n_obs == 3
    z = F.fuse([_est("L0"), _est("L0", i=1)])
    assert z.sigma_xy == 0 and z.pos == pytest.approx((0.1, -0.1, 0.82))


def test_grasp_constraint_replaces_only_the_closing_axis_component():
    e = _est("L3")
    c = F.grasp_constrain(e, hand_pos=(0.1, -0.1, 0.85), closing_world=(1.0, 0.0, 0.0))
    assert c.pos[0] == pytest.approx(0.1) and c.pos[1] == e.pos[1] and c.pos[2] == e.pos[2] and c.yaw == e.yaw and c.source.endswith("+grasp")


def test_grasp_tolerance_is_geometric():
    c = B.candidates("bar")[0]                                                    # bar: closing axis across its 36 mm width
    cl = np.array([np.cos(c["axis"]), np.sin(c["axis"]), 0.0])
    w = np.array([-cl[1], cl[0], 0.0])
    assert F.grasp_ok("bar", c, np.zeros(3), 0.0, cl)["ok"]
    slack = K.FINGER_OPEN_M - F.FINGER_CLEAR_M - 0.018
    assert F.grasp_ok("bar", c, np.append(cl[:2] * (slack - 1e-4), 0), 0.0, cl)["ok"] and not F.grasp_ok("bar", c, np.append(cl[:2] * (slack + 1e-3), 0), 0.0, cl)["fingers"]
    assert F.grasp_ok("bar", c, np.append(w[:2] * 0.036, 0), 0.0, cl)["ok"] and not F.grasp_ok("bar", c, np.append(w[:2] * 0.040, 0), 0.0, cl)["pads"]   # 45 mm half length less the 8 mm pad
    assert not F.grasp_ok("bar", c, np.array([0, 0, np.radians(40)]), 0.0, cl)["fingers"]         # turned: the long side comes under the fingers
    cc = B.candidates("can")[0]
    assert F.grasp_ok("can", cc, np.array([0.0, 0.009, 0.5]), 0.0, (1, 0, 0))["ok"] and not F.grasp_ok("can", cc, np.array([0.0, 0.011, 0.0]), 0.0, (1, 0, 0))["pads"]
    assert F.placement_ok([0.019, 0, 0]) and not F.placement_ok([0.019, 0.019, 0]) and not F.placement_ok([0, 0, np.radians(16)])


def _decide(strategy, nominal, region, p, n_obs=1):
    cands = [{"id": i} for i in "abc"]
    z = dict(zip("abc", (1.0, 2.0, 3.0)))
    return F.decide(strategy, cands, "a", dict(zip("abc", nominal)), z, dict(zip("abc", region)), dict(zip("abc", p)), n_obs=n_obs)


def test_default_is_kept_when_accepted_and_alternatives_are_ranked():
    assert _decide("nominal", (1, 1, 1), (1, 1, 1), (1, 1, 1)) == {"action": F.SELECT, "candidate": "a", "reason": "default accepted"}
    assert _decide("nominal", (0, 1, 1), (0, 0, 0), (0, 0, 0))["candidate"] == "c"          # best score
    assert _decide("conservative", (1, 1, 1), (0, 1, 0), (1, 1, 1))["candidate"] == "b"
    assert _decide("sampled", (1, 1, 1), (0, 0, 0), (0.5, 0.9, 0.8))["candidate"] == "b"    # largest fraction at or above tau
    assert _decide("sampled", (1, 1, 1), (0, 0, 0), (F.TAU, 0.9, 1.0))["candidate"] == "a"


def test_empty_accepted_set_is_never_executed():
    d = _decide("nominal", (0, 0, 0), (0, 0, 0), (0, 0, 0))
    assert d["action"] == F.ABSTAIN and d["candidate"] is None and d["reason"] == F.NO_NOMINAL
    for s in ("conservative", "sampled"):
        d = _decide(s, (1, 1, 0), (0, 0, 0), (0.5, 0.7, 0.0))
        assert d["action"] == F.ABSTAIN and d["reason"] == F.NO_ROBUST                      # nominally feasible, not robust: the uncertainty is the reason
        assert _decide(s, (0, 0, 0), (0, 0, 0), (0, 0, 0))["reason"] == F.NO_NOMINAL
    assert _decide("sampled_reobs", (1, 1, 0), (0, 0, 0), (0.5, 0.7, 0.0))["action"] == F.REOBSERVE
    assert _decide("sampled_reobs", (1, 1, 0), (0, 0, 0), (0.5, 0.7, 0.0), n_obs=F.MAX_OBSERVATIONS)["action"] == F.ABSTAIN     # the budget ends in an abstention
    assert _decide("sampled_reobs", (0, 0, 0), (0, 0, 0), (0, 0, 0))["action"] == F.ABSTAIN                                     # nothing nominal: a new look is not requested
    cands = [{"id": "a"}]
    assert F.decide("nominal", cands, "a", {"a": True}, {"a": 1.0}, valid=False) == {"action": F.ABSTAIN, "candidate": None, "reason": F.INVALID}


def test_handoff_verification_names_failed_checks():
    online = {"pad_contact": [True, True], "joint_margin_rad": [0.3] * 7, "joint_speed_max_rad_s": 0.01, "finger_speed_m_s": 0.0, "monitor": None, "finger_m": 0.018, "expected_finger_m": 0.018, "in_hand_m": 0.004}
    nominal = {"verdicts": {"kinematic": True, "clearance": True}}
    assert F.verify(online, nominal)["action"] == F.CONTINUE and F.verify(online, nominal, 0.9)["action"] == F.CONTINUE
    v = F.verify(online, nominal, 0.5)
    assert v["action"] == F.STOP and v["failed"] == ["robust"]
    v = F.verify({**online, "pad_contact": [True, False], "in_hand_m": 0.05}, {"verdicts": {"kinematic": True, "clearance": False}})
    assert v["action"] == F.STOP and set(v["failed"]) == {"grasp_contact", "object_in_hand", "clearance"}
    assert F.verify({**online, "joint_margin_rad": [0.04] + [0.3] * 6}, nominal)["failed"] == ["joint_margin"]      # the monitor's own margin, not a looser one


def test_footprint_fit_recovers_pose_up_to_symmetry():
    r = np.random.default_rng(0)
    for obj in ("bar", "slab", "post"):
        h = B.half_extents(obj)
        P = (r.uniform(-1, 1, (4000, 2)) * h[:2]) @ K.rz(0.4)[:2, :2].T + [0.05, -0.12]
        c, yaw = F.fit_top(P, "box", h)
        per = F.yaw_period("box", h)
        assert np.linalg.norm(c - [0.05, -0.12]) < 1e-3 and abs((yaw - 0.4 + per / 2) % per - per / 2) < np.radians(1.5), obj
        assert F.nearest_branch(yaw + per, 0.5, per) == pytest.approx(F.nearest_branch(yaw, 0.5, per))
    a = r.uniform(0, 2 * np.pi, 3000)
    rad = 0.02 * np.sqrt(r.uniform(0, 1, 3000))
    c, yaw = F.fit_top(np.stack([rad * np.cos(a), rad * np.sin(a)], 1) + [0.1, 0.2], "cylinder", B.half_extents("can"))
    assert np.linalg.norm(c - [0.1, 0.2]) < 1e-3 and yaw is None and F.nearest_branch(0.0, 0.7, 0.0) == 0.7 and F.yaw_period("cube", [0.02] * 3) == pytest.approx(np.pi / 2)


def test_frozen_protocol_matches_the_code():
    f = S.DOCS / "protocol.json"
    if not f.exists():
        pytest.skip("protocol not frozen in this checkout")
    p = json.loads(f.read_text())
    assert p["gates"] == json.loads(json.dumps(S.GATES)) and p["runs"] == json.loads(json.dumps(S.RUNS))
    assert p["uncertainty_proxy"]["levels"] == {k: {"sigma_xy_m": v[0], "sigma_yaw_rad": v[1]} for k, v in F.LEVELS.items()} and p["uncertainty_proxy"]["trunc"] == F.TRUNC
    c = p["strategies"]["constants"]
    assert (c["n_samples"], c["tau"], c["max_observations"]) == (F.N_SAMPLES, F.TAU, F.MAX_OBSERVATIONS) and c["clearance_min_m"] == B.CLEAR_MIN_M == 0.004
    assert p["strategies"]["names"] == F.STRATEGIES and K.MONITOR["joint_margin_rad"] == 0.05 and K.MAX_STEPS == 200      # no safety threshold or budget changed
