#!/usr/bin/env python3
"""F033 state-normalization contracts for the 26-D policy state (v2_dataset.base_frame_state).

Two contracts, both defined here and never mixed:

  LEGACY     "state-norm-legacy-v1"   z = (x - mean) / (std + 1e-8)                      LeRobot MEAN_STD as trained (F028-F032)
  CORRECTED  "state-norm-floor-v2"    z = (x - mean) / (max(std, floor) + 1e-8)          per-feature documented floor

The 1e-8 is kept in the corrected contract so that every feature whose standard deviation is above its floor is
normalized bit-identically to the legacy contract. Dimension (26) and feature order are unchanged. The floors are
physical scales chosen before any corrected evaluation (FIELDS below); only the three base-displacement features of
the F028 statistics are below their floor. The corrected contract validates its input (shape, finiteness, physical
range) and raises instead of amplifying.

The F028-F032 checkpoints, their saved normalizer files and the legacy server (v2_f028_goal.py serve) are not changed:
the corrected contract is applied in memory by this module's own server. A corrected run of a checkpoint trained with
the legacy contract is a COUNTERFACTUAL evaluation of that checkpoint, not a corrected-training result.

  python v2_f033_norm.py serve <checkpoint>     policy server, corrected contract (training environment's Python)
  python v2_f033_norm.py check                  docs/v2_f033/contract_check.json: this module against the checkpoint's own preprocessor, CPU and GPU
  python v2_f033_norm.py audit                  docs/v2_f033/contract_audit.json: statistics and recorded-data ranges under both contracts
  python v2_f033_norm.py diag                   traces/v2/f033/diag/sensitivity.json: offline input-sensitivity diagnostic (E4)"""
import atexit
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
DOCS, TRACES = ROOT / "docs/v2_f033", ROOT / "traces/v2/f033"
LEGACY, CORRECTED = "state-norm-legacy-v1", "state-norm-floor-v2"
EPS = 1e-8
STATE_KEY, STATE_DIM = "observation.state", 26
F028_STATS = ROOT / "traces/v2/f028/lerobot/train300/meta/stats.json"

# (first index, count, name, unit, std floor, physical range of the raw value). Order = v2_dataset.base_frame_state.
#   joint position   0.01 rad   : about 0.6 degrees, a small but deliberate joint motion; Panda limits +- 0.1 rad
#   joint velocity   0.01 rad/s : half the skill's "settled" speed; +- 10 rad/s is far above the Panda limit (2.6)
#   end-effector pos 0.005 m    : half the 10 mm goal tolerance; x, y in the base frame, z the world height
#   quaternion       0.01       : about 1 degree
#   gripper finger   0.001 m    : 1 mm of finger travel (travel 0-0.04 m per finger)
#   base x, y        0.01 m     : the 10 mm goal tolerance: a base shift this large moves the grasp out of tolerance
#   base yaw         0.01 rad   : moves the hand about 5 mm at a 0.5 m reach, the same scale as the x, y floor
FIELDS = [(0, 7, "joint_pos", "rad", 0.01, None), (7, 7, "joint_vel", "rad/s", 0.01, (-10.0, 10.0)), (14, 2, "eef_pos_xy_base", "m", 0.005, (-2.0, 2.0)), (16, 1, "eef_height_world", "m", 0.005, (-0.5, 2.5)),
          (17, 4, "eef_quat_base", "1", 0.01, (-1.001, 1.001)), (21, 2, "gripper_qpos", "m", 0.001, (-0.06, 0.06)), (23, 2, "base_displacement_xy", "m", 0.01, (-1.0, 1.0)), (25, 1, "base_displacement_yaw", "rad", 0.01, (-3.1416, 3.1416))]
JOINT_RANGE = np.array([[-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973], [-3.0718, -0.0698], [-2.8973, 2.8973], [-0.0175, 3.7525], [-2.8973, 2.8973]])
JOINT_MARGIN = 0.1
BASE = slice(23, 26)


def names():
    return [f"{n}[{i}]" if c > 1 else n for _, c, n, *_ in FIELDS for i in range(c)]


def units():
    return [u for _, c, _, u, *_ in FIELDS for _ in range(c)]


def floors():
    return np.concatenate([np.full(c, f) for _, c, _, _, f, _ in FIELDS])


def ranges():
    lo, hi = np.empty(STATE_DIM), np.empty(STATE_DIM)
    for a, c, _, _, _, r in FIELDS:
        lo[a:a + c], hi[a:a + c] = (JOINT_RANGE[:, 0] - JOINT_MARGIN, JOINT_RANGE[:, 1] + JOINT_MARGIN) if r is None else r
    return lo, hi


def corrected_std(std):
    """max(std, floor), on a numpy array or a torch tensor (dtype and device kept)."""
    f = floors()
    if isinstance(std, np.ndarray):
        return np.maximum(std, f.astype(std.dtype))
    import torch
    return torch.maximum(std, torch.as_tensor(f, dtype=std.dtype, device=std.device))


def validate(x):
    """Raise on a state that is not 26-D, not finite or outside the physical range of a feature."""
    a = x if isinstance(x, np.ndarray) else x.detach().cpu().numpy()
    if a.shape[-1] != STATE_DIM:
        raise ValueError(f"state has {a.shape[-1]} features, the contract has {STATE_DIM}")
    if not np.isfinite(a).all():
        raise ValueError(f"non-finite state feature(s): {[names()[i] for i in np.argwhere(~np.isfinite(a))[:, -1]]}")
    lo, hi = ranges()
    bad = (a < lo) | (a > hi)
    if bad.any():
        i = int(np.argwhere(bad)[0, -1])
        raise ValueError(f"state feature {names()[i]} = {a[..., i].ravel()[np.argmax(bad[..., i].ravel())]:.6g} {units()[i]} is outside its physical range [{lo[i]:.4g}, {hi[i]:.4g}]")


def normalize(x, mean, std, version):
    """The state normalization of one contract. numpy or torch; the corrected contract validates its input first."""
    if version == LEGACY:
        return (x - mean) / (std + EPS)
    if version != CORRECTED:
        raise ValueError(f"unknown normalization contract {version!r}")
    validate(x)
    return (x - mean) / (corrected_std(std) + EPS)


def contract():
    """The frozen description of both contracts (written into the F033 protocol)."""
    return {"state_key": STATE_KEY, "dimension": STATE_DIM, "feature_order": names(), "units": units(),
            "legacy": {"version": LEGACY, "formula": "z = (x - mean) / (std + 1e-8)", "validation": "none"},
            "corrected": {"version": CORRECTED, "formula": "z = (x - mean) / (max(std, floor) + 1e-8)", "std_floor": floors().tolist(), "physical_range": [r.tolist() for r in ranges()],
                          "validation": "raises on wrong dimension, non-finite values or a feature outside its physical range",
                          "floor_basis": {"joint_pos": "0.01 rad, about 0.6 degrees", "joint_vel": "0.01 rad/s, half the skill's settled speed", "eef_pos": "0.005 m, half the 10 mm goal tolerance", "eef_quat": "0.01, about 1 degree",
                                          "gripper_qpos": "0.001 m of finger travel", "base_displacement_xy": "0.01 m, the goal position tolerance", "base_displacement_yaw": "0.01 rad, about 5 mm at the hand at 0.5 m reach"}},
            "statistics": "F028 training-set mean and standard deviation, unchanged, as stored in every checkpoint", "applies_to": "all environments identically"}


# ------------------------------------------------------------------------------------------------- checkpoint preprocessors
def normalizer_step(pre):
    steps = [s for s in pre.steps if STATE_KEY in getattr(s, "_tensor_stats", {})]
    assert len(steps) == 1 and abs(steps[0].eps - EPS) < 1e-20, "expected exactly one LeRobot normalizer step with eps 1e-8"
    return steps[0]


def set_std(pre, std):
    """Set the state standard deviation the checkpoint's in-memory normalizer divides by. LeRobot rebuilds its tensors from
    `step.stats` whenever the input device or dtype differs from the cached tensors (the first GPU call does), so the
    source statistics are changed and the tensors rebuilt from them; changing only the cached tensors is silently undone."""
    step = normalizer_step(pre)
    step.stats[STATE_KEY]["std"] = np.asarray(std, dtype=np.float32).copy()
    step.to()


def install(pre):
    """Switch a loaded checkpoint's in-memory preprocessor to the corrected contract. Nothing on disk changes.
    Returns the legacy mean and std (numpy copies) for reference computations."""
    st = normalizer_step(pre).stats[STATE_KEY]
    mean, std = np.asarray(st["mean"], np.float32).copy(), np.asarray(st["std"], np.float32).copy()
    assert std.shape == (STATE_DIM,)
    set_std(pre, corrected_std(std))
    return mean, std


def pipeline_state(pre, x):
    """The normalized state the model would receive for raw state x (numpy), through the checkpoint's own normalizer step on the GPU."""
    import torch
    return normalizer_step(pre)._normalize_observation({STATE_KEY: torch.from_numpy(np.asarray(x, np.float32)).cuda()}, inverse=False)[STATE_KEY].cpu().numpy()


def serve(ckpt):
    """F028's server loop, unchanged, with the corrected contract installed after loading and every request validated.
    Per-server input statistics go to $F033_NORM_STATS (requests, largest raw base displacement, largest |z|, and how
    many requests reach the model with an input that differs from the legacy contract's)."""
    import v2_f028_goal as G
    load0, predict0 = G.load, G.predict_chunk
    stat = {"contract": CORRECTED, "checkpoint": str(ckpt), "requests": 0, "requests_where_model_input_differs_from_legacy": 0, "max_abs_raw_base_displacement": [0.0, 0.0, 0.0],
            "max_abs_legacy_normalized_base": [0.0, 0.0, 0.0], "max_abs_corrected_normalized_base": [0.0, 0.0, 0.0], "max_abs_corrected_normalized_any": 0.0, "rejected": 0, "pipeline_mismatch": 0,
            "pipeline_verified": "every request: the checkpoint's own normalizer step output equals the corrected contract bit-for-bit"}
    out = os.environ.get("F033_NORM_STATS")
    ref = {}

    def flush():
        if out:
            Path(out).write_text(json.dumps(stat, indent=1))

    def load(c, device="cuda"):
        policy, pre, post = load0(c, device)
        ref["mean"], ref["std"] = install(pre)
        return policy, pre, post

    def predict(policy, pre, post, obs, seed=0):
        x = obs[STATE_KEY].detach().cpu().numpy().astype(np.float32)
        try:
            zc = normalize(x, ref["mean"], ref["std"], CORRECTED)
        except ValueError:
            stat["rejected"] += 1
            flush()
            raise
        zl = normalize(x, ref["mean"], ref["std"], LEGACY)
        if not np.array_equal(pipeline_state(pre, x), zc):                                    # the checkpoint's own normalizer must apply the corrected contract
            stat["pipeline_mismatch"] += 1
            flush()
            raise RuntimeError("the preprocessor's normalized state differs from the corrected contract")
        stat["requests"] += 1
        stat["requests_where_model_input_differs_from_legacy"] += int(not np.array_equal(zc, zl))
        for k, v in (("max_abs_raw_base_displacement", x[BASE]), ("max_abs_legacy_normalized_base", zl[BASE]), ("max_abs_corrected_normalized_base", zc[BASE])):
            stat[k] = np.maximum(stat[k], np.abs(v)).tolist()
        stat["max_abs_corrected_normalized_any"] = float(max(stat["max_abs_corrected_normalized_any"], np.abs(zc).max()))
        if stat["requests"] % 50 == 0:
            flush()
        return predict0(policy, pre, post, obs, seed=seed)

    G.load, G.predict_chunk = load, predict
    atexit.register(flush)
    G.serve(ckpt)


def check(name="treatment_s1000", n=200):
    """The corrected contract as it reaches the model in a real checkpoint (through the full preprocessor pipeline, installed
    before any call, as in the server) against this module's formula, on recorded tabletop and drawer frames, CPU and GPU;
    and that nothing on disk changed."""
    import hashlib
    import torch
    from torch.utils.data._utils.collate import default_collate
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import v2_f028_goal as G
    import v2_f032_stage3 as P32
    ck = ROOT / P32.CKPT[name]
    files = sorted(ck.glob("*normalizer*.safetensors"))
    before = [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
    X = {k: _frames(ROOT / r)[STATE_KEY][:: max(1, 5000 // n)][:n].astype(np.float32) for k, r in (("tabletop", "traces/v2/f028/lerobot/train300"), ("drawer", "traces/v2/f032/lerobot/train_new_treatment_0"))}
    ds = LeRobotDataset("v2/f032_train_new_treatment_0", root=ROOT / "traces/v2/f032/lerobot/train_new_treatment_0")
    obs = {k: v for k, v in ds[40].items() if k.startswith("observation.") or k == "task"}

    def full(pre, x):                                                                            # the whole pipeline, as predict_chunk calls it
        o = dict(obs)
        o[STATE_KEY] = torch.from_numpy(x)
        return pre(default_collate([o]))[STATE_KEY][0].float().cpu().numpy()
    x1 = X["drawer"][int(np.abs(X["drawer"][:, BASE]).max(1).argmax())]                          # the frame with the largest base displacement
    _, pre_l, _ = G.load(str(ck))
    leg_first = full(pre_l, x1)
    leg = {k: pipeline_state(pre_l, x) for k, x in X.items()}
    del pre_l
    policy, pre, post = G.load(str(ck))
    mean, std = install(pre)                                                                     # before any call, as in serve()
    cor_first = full(pre, x1)
    cor = {k: pipeline_state(pre, x) for k, x in X.items()}
    m_g, s_g = torch.from_numpy(mean).cuda(), torch.from_numpy(std).cuda()
    res = {"checkpoint": P32.CKPT[name], "frames_per_context": n, "saved_normalizer_files_unchanged": before == [hashlib.sha256(f.read_bytes()).hexdigest() for f in files],
           "first_call_full_pipeline_legacy_equals_module_legacy": bool(np.array_equal(leg_first, normalize(x1, mean, std, LEGACY))),
           "first_call_full_pipeline_corrected_equals_module_corrected": bool(np.array_equal(cor_first, normalize(x1, mean, std, CORRECTED))),
           "first_call_base_features_legacy_corrected": [leg_first[BASE].tolist(), cor_first[BASE].tolist()]}
    for k, x in X.items():
        gpu = normalize(torch.from_numpy(x).cuda(), m_g, s_g, CORRECTED).cpu().numpy()
        cpu = normalize(x, mean, std, CORRECTED)
        res[k] = {"pipeline_legacy_equals_module_legacy": bool(np.array_equal(leg[k], normalize(x, mean, std, LEGACY))), "pipeline_corrected_equals_module_corrected_gpu": bool(np.array_equal(cor[k], gpu)),
                  "cpu_gpu_max_abs_difference": float(np.abs(cpu - gpu).max()), "legacy_equals_corrected_bitwise": bool(np.array_equal(leg[k], cor[k])), "features_0_to_22_bitwise_equal": bool(np.array_equal(leg[k][:, :23], cor[k][:, :23])),
                  "legacy_base_abs_max": float(np.abs(leg[k][:, BASE]).max()), "corrected_base_abs_max": float(np.abs(cor[k][:, BASE]).max())}
    bad = torch.from_numpy(X["drawer"][0].copy())
    bad[3] = float("nan")
    try:
        normalize(bad.cuda(), m_g, s_g, CORRECTED)
        res["nonfinite_gpu_input_rejected"] = False
    except ValueError:
        res["nonfinite_gpu_input_rejected"] = True
    res["first_call_differs_between_contracts"] = bool(not np.array_equal(leg_first, cor_first))
    res["ok"] = bool(res["first_call_differs_between_contracts"] and res["saved_normalizer_files_unchanged"] and res["first_call_full_pipeline_corrected_equals_module_corrected"] and res["first_call_full_pipeline_legacy_equals_module_legacy"] and res["nonfinite_gpu_input_rejected"]
                     and all(res[k]["pipeline_corrected_equals_module_corrected_gpu"] and res[k]["pipeline_legacy_equals_module_legacy"] and res[k]["features_0_to_22_bitwise_equal"] for k in X) and res["tabletop"]["legacy_equals_corrected_bitwise"])
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "contract_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    assert res["ok"]


# ---------------------------------------------------------------------------------------------------------------- audit
def _frames(root):
    import pandas as pd
    fs = sorted(Path(root).glob("data/**/*.parquet"))
    return {k: np.stack(pd.concat([pd.read_parquet(f, columns=[k]) for f in fs])[k].to_numpy()).astype(np.float64) for k in (STATE_KEY, "action", "observation.goal")}


def audit():
    """Root-cause numbers: which normalized features have (near-)zero variance in the F028 statistics, what the recorded
    data of every context look like on them, and the normalized ranges under both contracts."""
    st = json.loads(F028_STATS.read_text())
    mean, std = (np.asarray(st[STATE_KEY][k], np.float64) for k in ("mean", "std"))
    sets = {"f028_train300": "traces/v2/f028/lerobot/train300", "f031_treatment_train (F028 + Stack replay)": "traces/v2/f031/lerobot/treatment_train",
            **{f"f032_control_new_{i}": f"traces/v2/f032/lerobot/train_new_control_{i}" for i in range(4)}, **{f"f032_drawer_new_{i}": f"traces/v2/f032/lerobot/train_new_treatment_{i}" for i in range(4)}}
    res = {"statistics_source": str(F028_STATS.relative_to(ROOT)), "state": {"feature": names(), "unit": units(), "f028_mean": mean.tolist(), "f028_std": std.tolist(), "floor": floors().tolist(),
                                                                              "std_over_floor": [float(s / f) for s, f in zip(std, floors())], "below_floor": [n for n, s, f in zip(names(), std, floors()) if s < f]},
           "other_normalized_features": {}, "datasets": {}}
    for k in ("action", "observation.goal"):
        s = np.asarray(st[k]["std"], np.float64)
        res["other_normalized_features"][k] = {"zero_variance_dimensions": np.flatnonzero(s == 0).tolist(), "smallest_nonzero_std": float(s[s > 0].min()), "constant_value": {int(i): float(st[k]["mean"][i]) for i in np.flatnonzero(s == 0)}}
    lo, hi = ranges()
    for name, root in sets.items():
        d = _frames(ROOT / root)
        x = d[STATE_KEY]
        zl, zc = normalize(x, mean, std, LEGACY), normalize(x, mean, std, CORRECTED)             # the corrected call also validates every recorded frame
        same = np.array_equal(zl, zc)
        r = {"frames": int(len(x)), "base_displacement_abs_max": np.abs(x[:, BASE]).max(0).tolist(), "base_displacement_exactly_zero": bool((x[:, BASE] == 0).all()),
             "legacy_normalized_base_abs_p50_max": [np.median(np.abs(zl[:, BASE]), 0).tolist(), np.abs(zl[:, BASE]).max(0).tolist()], "corrected_normalized_base_abs_max": np.abs(zc[:, BASE]).max(0).tolist(),
             "corrected_normalized_abs_max_per_feature": np.abs(zc).max(0).round(3).tolist(), "legacy_and_corrected_normalization_identical_on_every_frame": bool(same),
             "features_other_than_base_identical": bool(np.array_equal(zl[:, :23], zc[:, :23])), "within_physical_range": True,
             "smallest_margin_to_physical_range": float(np.minimum(x - lo, hi - x).min())}
        for k in ("action", "observation.goal"):
            z = np.flatnonzero(np.asarray(st[k]["std"]) == 0)
            r[f"{k}_zero_variance_dimensions_deviate_from_constant_by_at_most"] = float(np.abs(d[k][:, z] - np.asarray(st[k]["mean"])[z]).max()) if len(z) else 0.0
        res["datasets"][name] = r
        print(name, r["frames"], r["base_displacement_abs_max"], same, flush=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "contract_audit.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------------------------------------------- diag
DIAG = {"shards": [0, 1, 2, 3], "episode_stride": 10, "frames_per_episode": "steps 2, n//3 and 2n//3",
        "legacy_conditions": {"legacy": 1.0, "legacy_sign_flipped": -1.0, "legacy_x0.1": 0.1, "legacy_x10": 10.0},
        "corrected_conditions": {"corrected": "recorded base displacement", "zero": "base displacement set to 0 (identical under both contracts)", "corrected_+10mm_x": [0.01, 0, 0], "corrected_-10mm_x": [-0.01, 0, 0],
                                 "corrected_+50mm_x": [0.05, 0, 0], "corrected_+0.05rad_yaw": [0, 0, 0.05]},
        "held_fixed": "images, goal, instruction, the other 23 state features and the sampling-noise seed (frame index)"}


def diag():
    """E4, offline: the command of every evaluated checkpoint on recorded drawer frames under the legacy contract, the
    corrected contract and with the three base features at zero, plus sign and magnitude variations. Not closed loop."""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import v2_f028_goal as G
    import v2_f028_skill as K
    import v2_f032_stage3 as P32
    idx = []
    for s in DIAG["shards"]:
        root = ROOT / f"traces/v2/f032/lerobot/train_new_treatment_{s}"
        ds = LeRobotDataset(f"v2/f032_train_new_treatment_{s}", root=root)
        eps = json.loads((root / "meta" / "f028_source.json").read_text())["episodes"]
        starts = np.cumsum([0] + [e["steps"] for e in eps])
        idx += [(ds, int(starts[e["episode_index"]] + t)) for e in eps[::DIAG["episode_stride"]] for t in (2, e["steps"] // 3, 2 * e["steps"] // 3)]
    out = {"design": DIAG, "frames": len(idx), "frames_are": "F032 drawer training frames (seen by the treatment models in training)", "models": {}}
    for name, ck in P32.CKPT.items():
        policy, pre, post = G.load(str(ROOT / ck))
        st = normalizer_step(pre).stats[STATE_KEY]
        mean, std = np.asarray(st["mean"], np.float32).copy(), np.asarray(st["std"], np.float32).copy()
        std_corr, current = corrected_std(std), [None]
        rows = []
        for j, (ds, i) in enumerate(idx):
            obs = {k: v for k, v in ds[i].items() if k.startswith("observation.") or k == "task"}
            x0 = obs[STATE_KEY].clone()

            def run(version, base):
                if current[0] != version:
                    set_std(pre, std if version == LEGACY else std_corr)
                    current[0] = version
                o, s = dict(obs), x0.clone()
                s[BASE] = base
                o[STATE_KEY] = s
                assert np.array_equal(pipeline_state(pre, s.numpy()), normalize(s.numpy(), mean, std, version) if version == LEGACY else (s.numpy() - mean) / (std_corr + np.float32(EPS))), "the preprocessor does not apply the requested contract"
                c = G.predict_chunk(policy, pre, post, o, seed=j)[:K.EXEC_CHUNK]
                return {"cmd": c[:, :6].clip(-1, 1).mean(0), "disp_mm": c[:, :3].clip(-1, 1).sum(0) * K.ARM_SCALE[0] * 1e3, "close": float(np.mean(c[:, 6] > 0))}
            r = {k: run(LEGACY, f * x0[BASE]) for k, f in DIAG["legacy_conditions"].items()}
            r["corrected"], r["zero"] = run(CORRECTED, x0[BASE]), run(CORRECTED, torch.zeros(3))
            r["zero_under_legacy"] = run(LEGACY, torch.zeros(3))
            for k, v in DIAG["corrected_conditions"].items():
                if isinstance(v, list):
                    r[k] = run(CORRECTED, torch.tensor(v, dtype=x0.dtype))
            zl = np.abs(normalize(x0.numpy(), mean, std, LEGACY)[BASE])
            zc = np.abs(normalize(x0.numpy(), mean, std, CORRECTED)[BASE])
            rows.append({"legacy_z": zl, "corrected_z": zc, **{k: v for k, v in r.items()}})

        def cmp(a, b):
            d = np.array([np.linalg.norm(r[a]["disp_mm"] - r[b]["disp_mm"]) for r in rows])
            ang = np.array([np.linalg.norm(r[a]["cmd"][3:6] - r[b]["cmd"][3:6]) for r in rows])
            cos = np.array([r[a]["disp_mm"] @ r[b]["disp_mm"] / (np.linalg.norm(r[a]["disp_mm"]) * np.linalg.norm(r[b]["disp_mm"]) + 1e-12) for r in rows])
            return {"hand_displacement_difference_mm_p50_p90_max": [round(float(v), 3) for v in (*np.percentile(d, [50, 90]), d.max())], "rotation_command_difference_p50_p90": [round(float(v), 4) for v in np.percentile(ang, [50, 90])],
                    "displacement_cosine_p50_p10": [round(float(v), 3) for v in np.percentile(cos, [50, 10])], "gripper_command_changed_frames": int(sum(abs(r[a]["close"] - r[b]["close"]) > 0.5 for r in rows))}
        pairs = [("legacy", "corrected"), ("legacy", "zero"), ("corrected", "zero"), ("zero", "zero_under_legacy"), ("legacy", "legacy_sign_flipped"), ("legacy", "legacy_x0.1"), ("legacy", "legacy_x10"),
                 ("corrected", "corrected_+10mm_x"), ("corrected", "corrected_-10mm_x"), ("corrected_+10mm_x", "corrected_-10mm_x"), ("corrected", "corrected_+50mm_x"), ("corrected", "corrected_+0.05rad_yaw")]
        out["models"][name] = {"hand_displacement_per_chunk_mm_p50": round(float(np.median([np.linalg.norm(r["legacy"]["disp_mm"]) for r in rows])), 2),
                               "normalized_base_abs_legacy_p50_max": [np.median([r["legacy_z"] for r in rows], 0).round(1).tolist(), np.max([r["legacy_z"] for r in rows], 0).round(1).tolist()],
                               "normalized_base_abs_corrected_p50_max": [np.median([r["corrected_z"] for r in rows], 0).round(5).tolist(), np.max([r["corrected_z"] for r in rows], 0).round(5).tolist()],
                               "comparisons": {f"{a} vs {b}": cmp(a, b) for a, b in pairs}}
        print(name, json.dumps(out["models"][name]["comparisons"]["legacy vs corrected"]), flush=True)
        del policy
    (TRACES / "diag").mkdir(parents=True, exist_ok=True)
    (TRACES / "diag" / "sensitivity.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] == "serve":
        serve(a[2])
    elif len(a) > 1 and a[1] == "check":
        check()
    elif len(a) > 1 and a[1] == "audit":
        audit()
    elif len(a) > 1 and a[1] == "diag":
        diag()
    else:
        sys.exit(__doc__)
