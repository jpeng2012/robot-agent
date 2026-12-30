#!/usr/bin/env python3
"""SCALE001-M1-B1: the UNCHANGED `lerobot-eval` (LeRobot v0.7.0), with passive recording for failure diagnosis.
(Derived from scale001_eval_recorder.py, which stays unchanged for M0/M1-A. Additions: predicted action chunks in the
policy's normalized space with their prediction step, the served instruction per episode, frames every M0_FRAME_EVERY
steps, default 10.)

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
_ev = open(os.path.join(OUT, "events.jsonl"), "a")
_st = {"ep": -1, "step": 0, "seed": None, "f": None, "succ": False, "last_obs": None, "t_reset": None, "chunks": [], "chunk_steps": [], "instruction": None}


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


def _close_episode(reason):
    if _st["f"] is None:
        return
    if _st["last_obs"] is not None:
        _frames(_st["last_obs"], f"s{_st['step']:04d}_last")
    summ = {"episode": _st["ep"], "seed": _st["seed"], "steps": _st["step"], "success_signal_seen": _st["succ"], "closed_by": reason, "wall_s": round(time.time() - _st["t_reset"], 2),
            "instruction": _st["instruction"], "predictions": len(_st["chunks"])}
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
    t = time.time()
    obs, info = _reset(self, *a, **kw)
    seed = kw.get("seed")
    _st.update(ep=_st["ep"] + 1, step=0, seed=(seed[0] if isinstance(seed, (list, tuple)) else seed), succ=False, last_obs=obs, t_reset=t, chunks=[], chunk_steps=[])
    try:
        _st["instruction"] = list(self.latest.task)[0]
    except Exception:  # noqa: BLE001
        _st["instruction"] = None
    d = os.path.join(OUT, f"ep{_st['ep']:02d}_seed{_st['seed']}")
    os.makedirs(d, exist_ok=True)
    _st["f"] = open(os.path.join(d, "steps.jsonl"), "a")
    _, state = _split(obs)
    _st["f"].write(json.dumps({"step": 0, "state": state}) + "\n")
    _frames(obs, "s0000_initial")
    event(kind="reset", episode=_st["ep"], seed=_st["seed"], reset_s=round(time.time() - t, 2))
    return obs, info


def step(self, actions):
    obs, rew, term, trunc, info = _step(self, actions)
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
    if bool(np.asarray(term).reshape(-1)[0]) or bool(np.asarray(trunc).reshape(-1)[0]):
        _close_episode("terminated" if bool(np.asarray(term).reshape(-1)[0]) else "truncated")
    return obs, rew, term, trunc, info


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
    try:
        _st["chunks"].append(out.detach().float().cpu().numpy()[0])
        _st["chunk_steps"].append(_st["step"])
    except Exception:  # noqa: BLE001
        pass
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
