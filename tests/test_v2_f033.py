"""F033 input contract: floors, constant features, small base displacement, unchanged features, ordering and units,
CPU/GPU consistency, legacy/corrected isolation, loud failure on invalid input, and the frozen protocol and outcome rule."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f033_norm as N  # noqa: E402

# F028 statistics of the state (mean, std), as stored in every checkpoint: the last three (base displacement) are constant.
MEAN = np.array([-0.003, 0.761, -0.003, -2.028, 0.005, 2.877, 0.78, -0.002, 0.136, 0.001, 0.072, 0.001, 0.057, -0.011, 0.579, -0.002, 0.886, 0.048, 0.647, 0.644, 0.048, 0.037, -0.037, 0.0, 0.0, 0.0])
STD = np.array([0.2083, 0.1861, 0.156, 0.2372, 0.2328, 0.2239, 0.9538, 0.179, 0.199, 0.1626, 0.2347, 0.3433, 0.2921, 0.6347, 0.0541, 0.1007, 0.0589, 0.0495, 0.2823, 0.2783, 0.0483, 0.0066, 0.0066, 0.0, 0.0, 0.0])


def state(base=(0.0, 0.0, 0.0)):
    x = MEAN.copy()
    x[23:] = base
    return x


def test_feature_order_units_and_floors():
    assert len(N.names()) == len(N.units()) == len(N.floors()) == N.STATE_DIM == 26
    assert N.names()[0] == "joint_pos[0]" and N.names()[7] == "joint_vel[0]" and N.names()[14:17] == ["eef_pos_xy_base[0]", "eef_pos_xy_base[1]", "eef_height_world"]
    assert N.names()[17] == "eef_quat_base[0]" and N.names()[21:23] == ["gripper_qpos[0]", "gripper_qpos[1]"] and N.names()[23:] == ["base_displacement_xy[0]", "base_displacement_xy[1]", "base_displacement_yaw"]
    assert N.units()[23:] == ["m", "m", "rad"] and N.floors()[23:].tolist() == [0.01, 0.01, 0.01]
    assert (STD[:23] > 4 * N.floors()[:23]).all() and (STD[23:] < N.floors()[23:]).all()      # only the base features are below their floor
    lo, hi = N.ranges()
    assert (lo < MEAN).all() and (MEAN < hi).all()


def test_constant_training_feature_is_not_amplified():
    x = state()
    assert np.array_equal(N.normalize(x, MEAN, STD, N.CORRECTED)[23:], np.zeros(3)) and np.array_equal(N.normalize(x, MEAN, STD, N.LEGACY)[23:], np.zeros(3))
    assert np.array_equal(N.corrected_std(np.zeros(26)), N.floors())                         # every zero-variance feature gets its floor
    near = STD.copy()
    near[23:] = 1e-12                                                                        # near-zero variance is handled like zero variance
    assert np.allclose(N.normalize(state((1e-4, 0, 0)), MEAN, near, N.CORRECTED)[23], 1e-2, rtol=1e-5)


def test_small_base_displacement():
    x = state((7.4e-5, 1.6e-4, 6.5e-4))                                                      # the largest drift in F032's drawer training frames
    zl, zc = N.normalize(x, MEAN, STD, N.LEGACY), N.normalize(x, MEAN, STD, N.CORRECTED)
    assert np.allclose(zl[23:], [7400, 16000, 65000], rtol=1e-6) and np.allclose(zc[23:], [0.0074, 0.016, 0.065], rtol=1e-5)
    assert np.allclose(N.normalize(state((0.01, -0.01, 0.01)), MEAN, STD, N.CORRECTED)[23:], [1, -1, 1], rtol=1e-5)      # one floor = one unit, sign kept


def test_features_above_the_floor_are_bit_identical():
    rng = np.random.default_rng(0)
    for dtype in (np.float32, np.float64):
        m, s = MEAN.astype(dtype), STD.astype(dtype)
        for _ in range(50):
            x = (MEAN + rng.normal(size=26) * STD * 0.5).astype(dtype)
            x[17:21] = np.clip(x[17:21], -1, 1)
            zl, zc = N.normalize(x, m, s, N.LEGACY), N.normalize(x, m, s, N.CORRECTED)
            assert np.array_equal(zl, zc) and zc.dtype == dtype                              # fixed base: the two contracts give the same input
            x[23:] = 1e-4
            assert np.array_equal(N.normalize(x, m, s, N.LEGACY)[:23], N.normalize(x, m, s, N.CORRECTED)[:23])


def test_legacy_and_corrected_are_isolated():
    s0, x = STD.copy(), state((1e-4, 0, 0))
    c = N.corrected_std(STD)
    assert c is not STD and np.array_equal(STD, s0) and np.array_equal(c[:23], STD[:23])   # the legacy statistics are not modified
    assert N.normalize(x, MEAN, STD, N.LEGACY)[23] == pytest.approx(1e4)                     # legacy behaviour is reproduced, not "fixed"
    assert np.array_equal(STD, s0)
    with pytest.raises(ValueError):
        N.normalize(x, MEAN, STD, "state-norm-v3")
    assert N.contract()["legacy"]["version"] == N.LEGACY != N.contract()["corrected"]["version"] == N.CORRECTED


def test_invalid_input_fails_loudly():
    for bad in (np.nan, np.inf, -np.inf):
        x = state()
        x[3] = bad
        with pytest.raises(ValueError, match="non-finite"):
            N.normalize(x, MEAN, STD, N.CORRECTED)
    with pytest.raises(ValueError, match="features"):
        N.normalize(np.zeros(23), MEAN[:23], STD[:23], N.CORRECTED)
    for i, v in ((23, 5.0), (25, 10.0), (0, 4.0), (21, 1.0), (16, 9.0)):
        x = state()
        x[i] = v
        with pytest.raises(ValueError, match="physical range"):
            N.normalize(x, MEAN, STD, N.CORRECTED)
    N.normalize(state((0.3, -0.3, 1.0)), MEAN, STD, N.CORRECTED)                             # a real base motion is valid input


def test_cpu_gpu_and_numpy_consistency():
    torch = pytest.importorskip("torch")
    x = state((7.4e-5, -1.6e-4, 6.5e-4)).astype(np.float32)
    m, s = MEAN.astype(np.float32), STD.astype(np.float32)
    ref = N.normalize(x, m, s, N.CORRECTED)
    cpu = N.normalize(torch.from_numpy(x), torch.from_numpy(m), torch.from_numpy(s), N.CORRECTED)
    assert cpu.dtype == torch.float32 and np.allclose(cpu.numpy(), ref, rtol=1e-6, atol=1e-7)
    try:
        usable = torch.cuda.is_available() and bool((torch.zeros(2).cuda() + 1).sum().item() == 2)
    except Exception:
        usable = False                                                                       # no GPU usable by this environment's torch; the GPU half runs in `v2_f033_norm.py check`
    if usable:
        gpu = N.normalize(torch.from_numpy(x).cuda(), torch.from_numpy(m).cuda(), torch.from_numpy(s).cuda(), N.CORRECTED)
        assert gpu.device.type == "cuda" and np.allclose(gpu.cpu().numpy(), cpu.numpy(), rtol=1e-6, atol=1e-7)
        with pytest.raises(ValueError):
            N.normalize(torch.full((26,), float("nan")).cuda(), torch.from_numpy(m).cuda(), torch.from_numpy(s).cuda(), N.CORRECTED)


def _e1(rates):
    """rates: {seed: {arm: (legacy, corrected)}} in points; minimal E1 structure for the outcome rule."""
    out = {}
    for s, d in rates.items():
        out[s] = {a: {"legacy_minus_corrected": {"stable_grasp": {"difference_points": {"estimate": l - c, "ci95": [l - c - 5, l - c + 5]}}}, "corrected": {"stable_grasp_rate": c / 100}} for a, (l, c) in d.items()}
        out[s]["advantage"] = {"corrected": {"stable_grasp": {"difference_points": {"estimate": d["treatment"][1] - d["control"][1]}}}}
    return out


def test_gates_and_outcome_rule():
    V = pytest.importorskip("v2_f033_validate")
    assert V.GATES["drawer_stable_grasp"] == 0.80 and V.GATES["drawer_margin_points"] == 15.0 and V.GATES["stack_regression_points"] == 5.0 and V.GATES["f028"] == V.P32.GATES["f028"]
    assert set(V.CKPT) == {f"{a}_{s}" for a in ("start", "control", "treatment") for s in V.SEEDS} and V.MODES == ("legacy", "corrected")
    lab = lambda r: V.outcome(_e1({s: r for s in V.SEEDS}))["label"]  # noqa: E731
    assert lab({"start": (67, 65), "control": (57, 60), "treatment": (92, 90)}) == "A"
    assert lab({"start": (67, 70), "control": (57, 70), "treatment": (92, 75)}) == "B"
    assert lab({"start": (67, 30), "control": (57, 30), "treatment": (92, 50)}) == "C"      # checked before A and B
    assert lab({"start": (67, 67), "control": (57, 57), "treatment": (92, 78)}) == "mixed"  # advantage kept, below 80%
    o = V.outcome(_e1({"s1000": {"start": (67, 65), "control": (57, 60), "treatment": (92, 90)}, "s2000": {"start": (45, 60), "control": (63, 70), "treatment": (88, 80)}}))
    assert o["label"] == "mixed" and o["D_flag_checkpoints_improving_on_both_seeds"] == []
    assert V.outcome(_e1({s: {"start": (40, 60), "control": (50, 52), "treatment": (90, 91)} for s in V.SEEDS}))["D_flag_checkpoints_improving_on_both_seeds"] == ["start"]


def test_frozen_protocol_matches_the_code():
    V = pytest.importorskip("v2_f033_validate")
    f = V.DOCS / "protocol.json"
    if not f.exists():
        pytest.skip("protocol not present")
    p = json.loads(f.read_text())
    assert p == json.loads(json.dumps(V.protocol()))
    assert p["normalization"]["corrected"]["std_floor"][23:] == [0.01, 0.01, 0.01] and len(p["E1"]["scenes"]) == 49 and len(p["H"]["scenes"]) == 50 and p["training"] == "none"
    assert p["E1"]["scenes"] == json.loads((V.P32.DOCS / "manifests.json").read_text())["E3"]["eligible"]


def test_recorded_checkpoint_pipeline_check():
    """`v2_f033_norm.py check` (training environment, GPU): the corrected contract reaches the model through the checkpoint's
    own preprocessor on its first call, the legacy path is unchanged, and no checkpoint file changed."""
    f = N.DOCS / "contract_check.json"
    if not f.exists():
        pytest.skip("contract check not present")
    c = json.loads(f.read_text())
    assert c["ok"] and c["first_call_full_pipeline_corrected_equals_module_corrected"] and c["first_call_differs_between_contracts"] and c["saved_normalizer_files_unchanged"]
    assert max(abs(v) for v in c["first_call_base_features_legacy_corrected"][0]) > 1000 and max(abs(v) for v in c["first_call_base_features_legacy_corrected"][1]) < 0.1
