#!/usr/bin/env python3
"""SCALE001-M2 RECOVERY HARNESS (experimental, separate from the official evaluator): copy of the M1-B2b recorder
(scale001_eval_recorder_b2b.py, unchanged) with per-episode ARMS. M2_CFG=<json>: task, relation, release_index_n,
settle_window W, persist P, max_interventions, corrective_instruction, priv_dir (host path of the server's privileged
directory). Each plan entry adds "arm" in A/B/C/D:
  A  no intervention (the B2b recorder's behaviour);
  B  blind event-triggered retry: at step t+W after a commanded-gripper open with release index k >= n (runtime
     signal), if the episode is still running and no newer gripper event happened, the policy's action queue is cleared
     so the next action comes from a new chunk predicted with the ORIGINAL instruction;
  C  oracle-triggered retry: same timing and the same queue clear, only if the evaluation-only relation (frozen
     layer-1 geometry, read from the privileged record of steps t+W-P+1 .. t+W, written by the server before it replied
     to step t+W) is False at all P steps;
  D  as C, and from the intervention on the task text given to the policy is the fixed corrective instruction.
At most max_interventions per episode. The oracle supplies only the predicate status at the trigger step; no pose,
coordinate or trajectory reaches the policy. Every arm LOGS the oracle status at each candidate trigger (evaluation
only); only C and D act on it. Policy-visible inputs in arm A are identical to the B2b recorder.

M1-B2b text follows.
 (scale001_eval_recorder_b2.py, unchanged) with ONE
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
CFG = json.loads(os.environ["M2_CFG"])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_m1b2_labels as _LB  # noqa: E402
_pol = {"policy": None}
_iv = {"pending": None, "clear_queue": False, "override": None, "n": 0, "log": [], "candidates": [], "n_open": 0}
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
            "instruction": _st["instruction"], "plan": _st["plan"], "interventions": list(_iv["log"]), "trigger_candidates": list(_iv["candidates"]), "torch_rng_after_reseed": _st["rng_after_reseed"], "first_chunk_sha256": _st["first_chunk_sha"],
            "predictions": len(_st["chunks"]), "grip_events": _st["grip_events"], "recorder": "scale001_eval_recorder_m2",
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
    _iv.update(pending=None, clear_queue=False, override=None, n=0, log=[], candidates=[], n_open=0)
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
    _m2_step(s, g)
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


def _oracle(step):
    """Evaluation-only: relation status at steps step-P+1..step from the server's privileged record of this episode."""
    f = os.path.join(CFG["priv_dir"], f"priv_{CFG['task']}_seed{_st['seed']}_ep{_st['ep']:02d}.jsonl")
    L = [json.loads(l) for l in open(f)]
    H, recs = L[0], {r["step"]: r for r in L[1:] if "step" in r}
    want = list(range(step - CFG["persist"] + 1, step + 1))
    if not all(w in recs for w in want):
        return {"status": "unavailable", "steps": want}
    vals = [bool(_LB.relations(CFG["task"], recs[w], H).get(CFG["relation"])) for w in want]
    return {"status": "violated" if not any(vals) else ("satisfied" if all(vals) else "mixed"), "values": vals, "steps": [want[0], want[-1]]}


def _m2_step(s, g):
    """Called after every env step s (the reply for step s has been received)."""
    arm = _st["plan"]["arm"]
    prev = _st["prev_grip"]
    if g is not None and prev is not None:
        for a0, a1 in ((prev[0], g[0]), (prev[1], g[1])):
            if (a0 >= 0.5) != (a1 >= 0.5):
                _iv["pending"] = None                       # a newer gripper event supersedes a pending trigger
                if a1 >= 0.5:
                    _iv["n_open"] += 1
                    if _iv["n_open"] >= CFG["release_index_n"]:
                        _iv["pending"] = {"release_step": s, "release_index": _iv["n_open"], "trigger_step": s + CFG["settle_window"]}
    p = _iv["pending"]
    if p is None or s != p["trigger_step"]:
        return
    _iv["pending"] = None
    orc = _oracle(s)                                        # logged in every arm (evaluation only)
    cand = {**p, "oracle": orc}
    act = False
    if _iv["n"] < CFG["max_interventions"]:
        act = arm == "B" or (arm in ("C", "D") and orc["status"] == "violated")
    cand["acted"] = act
    _iv["candidates"].append(cand)
    if act:
        _iv["n"] += 1
        _iv["clear_queue"] = True
        if arm == "D":
            _iv["override"] = CFG["corrective_instruction"]
        _iv["log"].append({"step": s, "arm": arm, "release_step": p["release_step"], "release_index": p["release_index"], "oracle_status": orc["status"],
                           "instruction": _iv["override"] or "original"})
        event(kind="intervention", episode=_st["ep"], step=s, arm=arm, oracle=orc["status"])


_call = C.RemoteVectorEnv.call


def call(self, name, *a, **kw):
    out = _call(self, name, *a, **kw)
    if name == "task_description" and _iv["override"] is not None:
        return tuple(_iv["override"] for _ in out)
    return out


C.RemoteVectorEnv.reset, C.RemoteVectorEnv.step, C.RemoteVectorEnv.call = reset, step, call

import torch  # noqa: E402
from lerobot.policies.pi05 import modeling_pi05 as M  # noqa: E402

_pac = M.PI05Policy.predict_action_chunk
_sel = M.PI05Policy.select_action


def select_action(self, *a, **kw):
    if _iv["clear_queue"]:
        _iv["clear_queue"] = False
        self._action_queue.clear()                          # action-queue reset: the next action comes from a new chunk
        event(kind="queue_cleared", episode=_st["ep"], step=_st["step"])
    return _sel(self, *a, **kw)


M.PI05Policy.select_action = select_action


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
