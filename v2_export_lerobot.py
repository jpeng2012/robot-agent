#!/usr/bin/env python3
"""Exports V2 episodes (v2_dataset.py format) to a LeRobot dataset for SmolVLA training, and verifies the round trip.
Run with the training environment's Python (LeRobot 0.6.x, dataset format v3); no simulation.

  python v2_export_lerobot.py export <out_root> <repo_id> [--segment extraction] [--state base] <episode_dir> [<episode_dir> ...]
  python v2_export_lerobot.py verify <out_root> <repo_id>

Exported per step t (the observation before action t): the three camera frames, the 26-D proprioceptive state, the
12-D environment action exactly as recorded, the simulator time, and the instruction. Not exported: privileged
simulator state, phase labels, outcomes. Camera identity, source episodes, seeds and outcomes are kept in a sidecar file
(meta/v2_source.json) that no training code reads.

--segment extraction keeps each episode up to the end of the frozen extraction checkpoint (the phase label is used
only to cut the episode; it is not exported) and uses the extraction instruction."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_dataset as DS  # noqa: E402

CAMERA_KEYS = {"robot0_agentview_left": "observation.images.camera1", "robot0_agentview_right": "observation.images.camera2", "robot0_eye_in_hand": "observation.images.camera3"}
STATE_NAMES = ([f"joint_pos_{i}" for i in range(7)] + [f"joint_vel_{i}" for i in range(7)] + ["eef_x", "eef_y", "eef_z", "eef_qw", "eef_qx", "eef_qy", "eef_qz", "finger_0", "finger_1", "base_x", "base_y", "base_yaw"])
EXTRACTION_INSTRUCTION = "take the measuring cup out of the drawer and hold it above the counter"
EXTRACTION_END_PHASE = "cp_extraction"


def features(h, w, state="world"):
    f = {k: {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channel"]} for k in CAMERA_KEYS.values()}
    f["observation.state"] = {"dtype": "float32", "shape": (26,), "names": STATE_NAMES if state == "world" else DS.BASE_STATE_NAMES}
    f["action"] = {"dtype": "float32", "shape": (12,), "names": DS.ACTION_LAYOUT}
    f["sim_time"] = {"dtype": "float32", "shape": (1,), "names": ["seconds"]}        # preserved for provenance; not an observation.* key, so not a policy input
    return f


def segment_length(meta, steps, segment):
    if segment is None:
        return int(meta["n_steps"])
    assert segment == "extraction"
    lab, names = steps["label.phase"], meta["phases"]
    assert EXTRACTION_END_PHASE in names and meta["outcome"].get("extraction_complete"), f"{meta['episode_id']}: extraction not completed"
    return int(np.max(np.nonzero(lab == names.index(EXTRACTION_END_PHASE))[0])) + 1


def export(out_root, repo_id, episode_dirs, segment=None, state="world"):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    out_root = Path(out_root)
    assert not out_root.exists(), "output exists: not overwritten"
    ds, src = None, []
    for ep_dir in episode_dirs:
        ep = Path(ep_dir)
        meta, S = DS.load_episode(ep)
        assert DS.validate_episode(ep, check_videos=False)["ok"] and S["obs.state_valid"].all(), f"{ep}: not a valid, complete episode"
        assert meta["split"] in DS.TRAINABLE, f"{ep}: split {meta['split']} is not a training split"
        cams = {c["id"]: c for c in meta["cameras"]}
        assert list(cams) == list(CAMERA_KEYS), f"camera set {list(cams)}"
        n = segment_length(meta, S, segment)
        if ds is None:
            c0 = meta["cameras"][0]
            ds = LeRobotDataset.create(repo_id=repo_id, fps=int(meta["fps"]), features=features(c0["height"], c0["width"], state), root=out_root, robot_type="PandaOmron", use_videos=True)
        X, A = DS.policy_state(S, state).astype(np.float32), S["action"].astype(np.float32)
        assert all(not DS.action_violations(a) for a in A[:n])
        readers = {cid: DS.video_frames(ep / cams[cid]["file"]) for cid in CAMERA_KEYS}
        task = EXTRACTION_INSTRUCTION if segment == "extraction" else meta["instruction"]
        for t in range(n):                                              # frame t is the observation before action t; the terminal frame is not exported
            frame = {key: next(readers[cid]) for cid, key in CAMERA_KEYS.items()}
            frame.update({"observation.state": X[t], "action": A[t], "sim_time": np.array([S["timestamp"][t]], np.float32), "task": task})
            ds.add_frame(frame)
        ds.save_episode()
        src.append({"episode_index": len(src), "source": str(ep_dir), "episode_id": meta["episode_id"], "seed": meta["seed"], "split": meta["split"], "steps_exported": n, "steps_source": int(meta["n_steps"]), "segment": segment or "complete",
                    "instruction": task, "outcome_label": meta["outcome"]["label"], "complete_task_success": meta["outcome"]["success"], "steps_sha256": DS.sha_file(ep / "steps.npz")})
    ds.finalize()
    (out_root / "meta" / "v2_source.json").write_text(json.dumps({"schema": DS.SCHEMA, "camera_keys": CAMERA_KEYS, "state_names": STATE_NAMES, "action_layout": DS.ACTION_LAYOUT, "action_semantics": DS.ACTION_SEMANTICS,
                                                                  "not_exported": DS.NOT_POLICY_INPUTS, "segment": segment or "complete", "state_frame": state, "state_names_exported": STATE_NAMES if state == "world" else DS.BASE_STATE_NAMES,
                                                                  "cameras": {c["id"]: {k: c.get(k) for k in ("width", "height", "calibration")} for c in meta["cameras"]}, "episodes": src}, indent=1))
    return src


def verify(out_root, repo_id, horizon=50):
    """Round trip: reload with the installed LeRobot reader and compare with the source episodes."""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    out_root = Path(out_root)
    side = json.loads((out_root / "meta" / "v2_source.json").read_text())
    ds = LeRobotDataset(repo_id, root=out_root)
    fps = ds.meta.fps
    dsc = LeRobotDataset(repo_id, root=out_root, delta_timestamps={"action": [i / fps for i in range(horizon)]})
    c, info = {}, {"episodes": len(side["episodes"]), "frames": len(ds), "lerobot_codebase_version": ds.meta.info.get("codebase_version") if isinstance(ds.meta.info, dict) else getattr(ds.meta.info, "codebase_version", None)}
    c["feature_keys"] = set(ds.meta.features) >= {"observation.state", "action", "sim_time", *CAMERA_KEYS.values()} and not any(k.startswith(("priv", "label")) or "phase" in k or "outcome" in k for k in ds.meta.features)
    c["policy_observation_keys_are_cameras_and_state_only"] = sorted(k for k in ds.meta.features if k.startswith("observation")) == sorted(["observation.state", *CAMERA_KEYS.values()])
    c["total_frames"] = len(ds) == sum(e["steps_exported"] for e in side["episodes"])
    hf = ds.hf_dataset.with_format("numpy") if hasattr(ds, "hf_dataset") else None
    col = lambda k: np.stack([np.asarray(ds.hf_dataset[i][k]) for i in range(len(ds))]) if hf is None else np.asarray(hf[k])
    A, X, EI, FI, TS, ST = col("action"), col("observation.state"), col("episode_index").reshape(-1), col("frame_index").reshape(-1), col("timestamp").reshape(-1), col("sim_time").reshape(-1)
    ok_a = ok_x = ok_b = ok_t = ok_s = ok_pad = ok_task = True
    img_err, img_best, img_n, start = [], [], {}, 0
    for e in side["episodes"]:
        meta, S = DS.load_episode(e["source"])
        n, sl = e["steps_exported"], slice(start, start + e["steps_exported"])
        ok_a &= bool(np.array_equal(A[sl], S["action"][:n].astype(np.float32)))
        ok_x &= bool(np.array_equal(X[sl], DS.policy_state(S, side.get("state_frame", "world"))[:n].astype(np.float32)))
        ok_b &= bool((EI[sl] == e["episode_index"]).all() and (FI[sl] == np.arange(n)).all())
        ok_t &= bool(np.allclose(TS[sl], np.arange(n) / fps, atol=1e-4))
        ok_s &= bool(np.allclose(ST[sl], S["timestamp"][:n], atol=1e-4))
        ok_task &= ds[start]["task"] == e["instruction"]
        # action chunks: indices clipped at the episode end, padding flagged, never reading the next episode
        _, idx, pad = DS.chunk_index({**S, "action": S["action"][:n], "obs.state_valid": S["obs.state_valid"][:n]}, horizon)
        for t in sorted({0, n // 2, n - horizon, n - 2, n - 1} & set(range(n))):
            it = dsc[start + t]
            ok_pad &= bool(np.array_equal(it["action"].numpy(), S["action"][:n].astype(np.float32)[idx[t]]) and np.array_equal(it["action_is_pad"].numpy(), pad[t]))
        # images: the exported frame t matches source frame t better than its neighbours
        cams = {c_["id"]: c_ for c_ in meta["cameras"]}
        for cid, key in CAMERA_KEYS.items():
            srcf = [f for i, f in zip(range(n + 1), DS.video_frames(Path(e["source"]) / cams[cid]["file"]))]
            moving = 0
            for t in range(1, n - 1, 37):
                if min(float(np.abs(srcf[t + L].astype(np.float32) - srcf[t]).mean()) for L in (-1, 1)) < 0.5:
                    continue                                            # a static scene cannot tell neighbouring frames apart
                im = (ds[start + t][key].permute(1, 2, 0).numpy() * 255.0)
                d = {L: float(np.abs(im - srcf[t + L].astype(np.float32)).mean()) for L in (-1, 0, 1)}
                img_err.append(d[0])
                img_best.append(d[0] <= min(d.values()) + 0.1)        # re-encoding noise is about 0.1 on slow frames; a one-frame shift costs the motion (>= 0.5)
                moving += 1
            img_n[key] = img_n.get(key, 0) + moving
        start += n
    c.update({"actions_exact": ok_a, "states_exact": ok_x, "episode_boundaries": ok_b, "timestamps_index_over_fps": ok_t, "sim_time_preserved": ok_s, "task_instruction": ok_task,
              "action_chunk_padding_matches_reference": ok_pad, "image_frame_alignment": all(img_best) and all(v >= 1 for v in img_n.values()), "image_reencode_error_small": max(img_err) < 6.0})
    # normalization statistics and the binary / constant channels
    st = ds.meta.stats
    mean, std = np.asarray(st["action"]["mean"], float), np.asarray(st["action"]["std"], float)
    c["stats_match_data"] = bool(np.allclose(mean, A.mean(0), atol=1e-4) and np.allclose(std, A.std(0), atol=1e-4))
    c["constant_channels_zero_variance"] = bool((std[DS.ACTION_UNUSED] == 0).all() and (mean[DS.ACTION_UNUSED] == 0).all())
    c["binary_channels_in_data"] = bool(np.isin(A[:, DS.ACTION_DISCRETE], (-1.0, 1.0)).all())
    z = (A - mean) / (std + 1e-8)                                       # LeRobot MEAN_STD normalization
    back = z * (std + 1e-8) + mean
    c["normalization_round_trip_finite_and_exact"] = bool(np.isfinite(z).all() and np.abs(back - A).max() < 1e-5)
    c["binary_channels_recoverable_by_sign_after_unnormalization"] = bool(np.array_equal(np.where(back[:, DS.ACTION_DISCRETE] >= 0, 1.0, -1.0), A[:, DS.ACTION_DISCRETE]))
    info.update({"state_frame": side.get("state_frame", "world"), "image_mean_abs_error_max": max(img_err), "image_alignment_frames_checked": img_n, "action_mean": mean.round(4).tolist(), "action_std": std.round(4).tolist(), "state_std_min": float(np.min(np.asarray(st["observation.state"]["std"]))),
                 "state_near_constant_dims": [STATE_NAMES[i] for i, s in enumerate(np.asarray(st["observation.state"]["std"])) if s < 1e-4]})
    c = {k: bool(v) for k, v in c.items()}
    return {"ok": all(c.values()), "checks": c, "info": info}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "export":
        args = sys.argv[4:]
        seg, state = None, "world"
        while args[:1] in (["--segment"], ["--state"]):
            if args[0] == "--segment":
                seg = args[1]
            else:
                state = args[1]
            args = args[2:]
        r = export(sys.argv[2], sys.argv[3], args, seg, state)
        print(json.dumps({"episodes": len(r), "frames": sum(e["steps_exported"] for e in r), "segment": seg or "complete", "state": state}))
    elif cmd == "verify":
        r = verify(sys.argv[2], sys.argv[3])
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["ok"] else 1)
    else:
        sys.exit(__doc__)
