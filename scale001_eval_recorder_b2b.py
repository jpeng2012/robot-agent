#!/usr/bin/env python3
"""SCALE001-M1-B2b: copy of the frozen M1-B2a runtime recorder (scale001_eval_recorder_b2.py, unchanged) with ONE
declared addition for repeated rollouts of the same development pair inside one evaluator process:

  M1B2B_PLAN=<json list>, one entry per episode index: {"env_seed": int, "policy_seed": int, "rollout": int}.
  At each reset the env seed sent to the simulator is REPLACED by the plan's env_seed (lerobot-eval would otherwise
  send start_seed + episode index), so the scene is that of the declared development pair; right after the reset
  returns, torch.manual_seed(policy_seed) reseeds the torch CPU and all CUDA generators (the source of the pi0.5
  flow-matching noise). Digests of the torch CPU / CUDA generator states after the reseed, and of the first predicted
  chunk, are written per episode, so RNG behaviour is recorded rather than assumed. The evaluator's own per-episode
  'seed' field in eval_info.json is therefore NOT the scene seed; the recorder's directory names and summaries are.
  Everything else (observations, actions, policy, cadence) is untouched.

M1-B2a text follows.
(Derived from scale001_eval_recorder_b1.py, which stays unchanged. Everything M1-B1 recorded is kept with the same
cadence: steps.jsonl, predicted chunks, reduced 120 x 160 frames every 10 steps. Additions, all from what the evaluator
already receives:
  - native-resolution (240 x 320, as delivered to the policy) JPEG (quality 90) of the three cameras
      * at every prediction boundary: the observation the policy predicts from (frames_native/s<step>_pred_<cam>.jpg);
      * around every commanded-gripper transition (runtime state entry 6 or 13 crossing 0.5 between consecutive steps):
        the two most recent multiples of 5 before the transition step t, step t, and t+5, t+10 (causal trigger;
        at most 40 transitions per episode); frames_native/s<step>_grip_<cam>.jpg;
      * the last observation of the episode;
  - a per-episode budget guard at reset (deadline, free disk, available host memory): if violated, the evaluator
    stops BEFORE that episode's reset, and the stop is recorded (guard_stop.json);
  - with M1B2_INTEGRITY=1: hashes of the observation and action arrays and digests of the python, numpy, torch and
    CUDA RNG states before and after every recorder section; mismatches are counted (integrity.json).
NOTE: the 14-D runtime "state" in the declared interface is the robot's joint DRIVE TARGETS and the COMMANDED
normalized gripper values (RoboTwin get_obs -> joint_action), not measured positions.)

  M0_RECORD_DIR=<dir> <policy-venv python> scale001_eval_recorder.py <lerobot-eval arguments ...>

Nothing that reaches the policy or the simulator is altered. Two methods are wrapped to OBSERVE only:
  RemoteVectorEnv.reset / .step   (client side): per step, the action actually sent, the returned 14-D state, reward,
                                  terminated, truncated and is_success; every 25th step, the first and the last step,
                                  the three camera images reduced 2x and stored as JPEG. Written incrementally, so a
                                  completed episode survives an interruption.
  PI05Policy.predict_action_chunk: wall time of every chunk prediction (CUDA synchronized before and after).
No simulator truth is read; only what the evaluator already receives."""
import io
import json
import os
import sys
import time

import numpy as np

OUT = os.environ["M0_RECORD_DIR"]
os.makedirs(OUT, exist_ok=True)
FRAME_EVERY = int(os.environ.get("M0_FRAME_EVERY", "10"))
INTEGRITY = os.environ.get("M1B2_INTEGRITY") == "1"
DEADLINE = float(os.environ.get("M1B2_DEADLINE", "inf"))
DISK_FLOOR = float(os.environ.get("M1B2_DISK_FLOOR_BYTES", "0"))
MEM_FLOOR_KB = float(os.environ.get("M1B2_MEM_FLOOR_KB", "0"))
MAX_GRIP_EVENTS = 40
_ig = {"step_sections": 0, "obs_or_action_changed": 0, "rng_changed": 0, "predict_sections": 0, "predict_rng_changed": 0, "predict_output_replaced": 0}
_ev = open(os.path.join(OUT, "events.jsonl"), "a")
PLAN = json.loads(os.environ["M1B2B_PLAN"])
_st = {"ep": -1, "step": 0, "seed": None, "f": None, "succ": False, "last_obs": None, "t_reset": None, "chunks": [], "chunk_steps": [], "instruction": None,
       "buf": [], "pending": set(), "grip_events": [], "prev_grip": None, "plan": None, "rng_after_reseed": None, "first_chunk_sha": None}


def event(**kw):
    _ev.write(json.dumps({"t": round(time.time(), 3), **kw}) + "\n")
    _ev.flush()


def _split(obs):
    imgs = {k: np.asarray(v) for k, v in obs.items() if np.asarray(v).dtype == np.uint8 and np.asarray(v).ndim == 4}
    state = next((np.asarray(v, dtype=np.float32)[0].tolist() for k, v in obs.items() if np.asarray(v).ndim == 2 and np.asarray(v).shape[-1] == 14), None)
    return imgs, state


def _frames(obs, tag):
    from PIL import Image
    imgs, _ = _split(obs)
    d = os.path.join(OUT, f"ep{_st['ep']:02d}_seed{_st['seed']}", "frames")
    os.makedirs(d, exist_ok=True)
    for k, v in imgs.items():
        Image.fromarray(v[0][::2, ::2]).save(os.path.join(d, f"{tag}_{k.split('.')[-1]}.jpg"), quality=85)


def _native(obs, step, reason):
    from PIL import Image
    imgs, _ = _split(obs)
    d = os.path.join(OUT, f"ep{_st['ep']:02d}_seed{_st['seed']}", "frames_native")
    os.makedirs(d, exist_ok=True)
    for k, v in imgs.items():
        f = os.path.join(d, f"s{step:04d}_{reason}_{k.split('.')[-1]}.jpg")
        if not os.path.exists(f):
            Image.fromarray(v[0]).save(f, quality=90)


def _digest_rng():
    import hashlib
    import pickle
    import random
    parts = [pickle.dumps(random.getstate()), pickle.dumps(np.random.get_state())]
    try:
        import torch
        parts.append(torch.get_rng_state().numpy().tobytes())
        if torch.cuda.is_available():
            parts.extend(s.cpu().numpy().tobytes() for s in torch.cuda.get_rng_state_all())
    except Exception:  # noqa: BLE001
        pass
    return hashlib.sha256(b"".join(parts)).hexdigest()


def _digest_arrays(*objs):
    import hashlib
    h = hashlib.sha256()

    def add(k, v):
        if isinstance(v, dict):
            for kk, vv in sorted(v.items()):
                add(f"{k}/{kk}", vv)
            return
        a = np.asarray(v.cpu() if hasattr(v, "cpu") else v)
        h.update(str(k).encode() + str(a.dtype).encode() + str(a.shape).encode() + (np.ascontiguousarray(a).tobytes() if a.dtype != object else repr(a).encode()))
    for i, o in enumerate(objs):
        add(str(i), o)
    return h.hexdigest()


def _guard():
    import shutil
    why = []
    if time.time() > DEADLINE:
        why.append("GPU-time deadline")
    if shutil.disk_usage("/").free < DISK_FLOOR:
        why.append("disk floor")
    try:
        avail = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
        if avail < MEM_FLOOR_KB:
            why.append("host memory floor")
    except Exception:  # noqa: BLE001
        avail = None
    return why, avail


def _close_episode(reason):
    if _st["f"] is None:
        return
    if _st["last_obs"] is not None:
        _frames(_st["last_obs"], f"s{_st['step']:04d}_last")
        _native(_st["last_obs"], _st["step"], "last")
    summ = {"episode": _st["ep"], "seed": _st["seed"], "steps": _st["step"], "success_signal_seen": _st["succ"], "closed_by": reason, "wall_s": round(time.time() - _st["t_reset"], 2),
            "instruction": _st["instruction"], "plan": _st["plan"], "torch_rng_after_reseed": _st["rng_after_reseed"], "first_chunk_sha256": _st["first_chunk_sha"],
            "predictions": len(_st["chunks"]), "grip_events": _st["grip_events"], "recorder": "scale001_eval_recorder_b2b",
            "integrity": dict(_ig) if INTEGRITY else None}
    if _st["chunks"]:
        np.savez_compressed(os.path.join(OUT, f"ep{_st['ep']:02d}_seed{_st['seed']}", "predicted_chunks.npz"), chunks=np.stack(_st["chunks"]).astype(np.float32), prediction_step=np.asarray(_st["chunk_steps"]),
                            note=np.asarray("policy output of predict_action_chunk, normalized action space (before the postprocessor); executed actions are in steps.jsonl"))
    json.dump(summ, open(os.path.join(OUT, f"ep{_st['ep']:02d}_seed{_st['seed']}", "summary.json"), "w"), indent=1)
    with open(os.path.join(OUT, "episodes.jsonl"), "a") as f:
        f.write(json.dumps(summ) + "\n")
    _st["f"].close()
    _st["f"] = None


from lerobot.env_server import client as C  # noqa: E402

_reset, _step = C.RemoteVectorEnv.reset, C.RemoteVectorEnv.step


def reset(self, *a, **kw):
    _close_episode("next reset")
    why, avail = _guard()
    event(kind="guard", episode=_st["ep"] + 1, ok=not why, why=why, mem_available_kb=avail)
    if why:
        json.dump({"stopped_before_episode": _st["ep"] + 1, "why": why, "t": time.time()}, open(os.path.join(OUT, "guard_stop.json"), "w"))
        raise SystemExit(f"[scale001] budget guard: {why}")
    t = time.time()
    plan = PLAN[_st["ep"] + 1]
    sent = kw.get("seed")
    kw["seed"] = [int(plan["env_seed"])]
    obs, info = _reset(self, *a, **kw)
    import hashlib
    import torch
    torch.manual_seed(int(plan["policy_seed"]))
    _st["rng_after_reseed"] = {"cpu": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()[:16],
                               "cuda": [hashlib.sha256(g.cpu().numpy().tobytes()).hexdigest()[:16] for g in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None}
    _st["plan"] = {**plan, "evaluator_seed_replaced": sent}
    _st["first_chunk_sha"] = None
    seed = kw.get("seed")
    _st.update(ep=_st["ep"] + 1, step=0, seed=(seed[0] if isinstance(seed, (list, tuple)) else seed), succ=False, last_obs=obs, t_reset=t, chunks=[], chunk_steps=[],
               buf=[], pending=set(), grip_events=[], prev_grip=None)
    try:
        _st["instruction"] = list(self.latest.task)[0]
    except Exception:  # noqa: BLE001
        _st["instruction"] = None
    d = os.path.join(OUT, f"ep{_st['ep']:02d}_seed{_st['seed']}")
    os.makedirs(d, exist_ok=True)
    _st["f"] = open(os.path.join(d, "steps.jsonl"), "a")
    _, state = _split(obs)
    _st["f"].write(json.dumps({"step": 0, "state": state}) + "\n")
    _st["prev_grip"] = (state[6], state[13]) if state else None
    _st["buf"] = [(0, {k: np.array(v) for k, v in _split(obs)[0].items()})]
    _frames(obs, "s0000_initial")
    event(kind="reset", episode=_st["ep"], seed=_st["seed"], plan=_st["plan"], reset_s=round(time.time() - t, 2))
    return obs, info


def step(self, actions):
    obs, rew, term, trunc, info = _step(self, actions)
    if INTEGRITY:
        d_arr, d_rng = _digest_arrays(obs, actions), _digest_rng()
    _record_step(obs, rew, term, trunc, info, actions)
    if INTEGRITY:
        _ig["step_sections"] += 1
        _ig["obs_or_action_changed"] += int(_digest_arrays(obs, actions) != d_arr)
        _ig["rng_changed"] += int(_digest_rng() != d_rng)
    return obs, rew, term, trunc, info


def _record_step(obs, rew, term, trunc, info, actions):
    _st["step"] += 1
    s = _st["step"]
    _, state = _split(obs)
    succ = info.get("is_success") if isinstance(info, dict) else None
    succ = bool(np.asarray(succ).reshape(-1)[0]) if succ is not None else None
    _st["succ"] = _st["succ"] or bool(succ)
    _st["f"].write(json.dumps({"step": s, "t": round(time.time(), 3), "action": np.asarray(actions, dtype=np.float32)[0].round(5).tolist(), "state": state, "reward": float(np.asarray(rew).reshape(-1)[0]),
                               "terminated": bool(np.asarray(term).reshape(-1)[0]), "truncated": bool(np.asarray(trunc).reshape(-1)[0]), "is_success": succ}) + "\n")
    _st["last_obs"] = obs
    if s % FRAME_EVERY == 0:
        _frames(obs, f"s{s:04d}")
    g = (state[6], state[13]) if state else None
    if g is not None and _st["prev_grip"] is not None and len(_st["grip_events"]) < MAX_GRIP_EVENTS:
        for arm, a0, a1 in (("left", _st["prev_grip"][0], g[0]), ("right", _st["prev_grip"][1], g[1])):
            if (a0 >= 0.5) != (a1 >= 0.5):
                _st["grip_events"].append({"step": s, "arm": arm, "to": "closed" if a1 < 0.5 else "open"})
                for bs, bimg in _st["buf"][-2:]:
                    _native(bimg, bs, "grip")
                _native(obs, s, "grip")
                _st["pending"].update({s + 5, s + 10})
    _st["prev_grip"] = g
    if s in _st["pending"]:
        _native(obs, s, "grip")
        _st["pending"].discard(s)
    if s % 5 == 0:
        _st["buf"] = (_st["buf"] + [(s, {k: np.array(v) for k, v in _split(obs)[0].items()})])[-2:]
    if bool(np.asarray(term).reshape(-1)[0]) or bool(np.asarray(trunc).reshape(-1)[0]):
        _close_episode("terminated" if bool(np.asarray(term).reshape(-1)[0]) else "truncated")


C.RemoteVectorEnv.reset, C.RemoteVectorEnv.step = reset, step

import torch  # noqa: E402
from lerobot.policies.pi05 import modeling_pi05 as M  # noqa: E402

_pac = M.PI05Policy.predict_action_chunk


def predict_action_chunk(self, *a, **kw):
    torch.cuda.synchronize()
    t = time.perf_counter()
    event(kind="chunk_start", episode=_st["ep"], step=_st["step"])
    out = _pac(self, *a, **kw)
    torch.cuda.synchronize()
    event(kind="chunk_end", episode=_st["ep"], step=_st["step"], chunk_s=round(time.perf_counter() - t, 4))
    if INTEGRITY:
        d_rng, ref = _digest_rng(), out
    try:
        _st["chunks"].append(out.detach().float().cpu().numpy()[0])
        if _st["first_chunk_sha"] is None:
            import hashlib
            _st["first_chunk_sha"] = hashlib.sha256(_st["chunks"][-1].tobytes()).hexdigest()[:16]
        _st["chunk_steps"].append(_st["step"])
        if _st["last_obs"] is not None:
            _native(_st["last_obs"], _st["step"], "pred")
    except Exception:  # noqa: BLE001
        pass
    if INTEGRITY:
        _ig["predict_sections"] += 1
        _ig["predict_rng_changed"] += int(_digest_rng() != d_rng)
        _ig["predict_output_replaced"] += int(out is not ref)
    return out


M.PI05Policy.predict_action_chunk = predict_action_chunk

if __name__ == "__main__":
    from lerobot.scripts.lerobot_eval import main
    event(kind="evaluator_start", argv=sys.argv[1:])
    try:
        main()
    finally:
        _close_episode("evaluator exit")
        event(kind="evaluator_exit")
