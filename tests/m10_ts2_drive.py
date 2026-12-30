"""Drives the FROZEN M4 recorder through m10_ts2_client (over m10_ts_client and scale001_eval_recorder_m10ho) on CPU, with
stand-ins for the simulator client, for pi0.5 (an action queue refilled in chunks; it opens a gripper every 60 steps) and for
the sandboxed program (a scripted CapabilityRunner that writes its runtime input files as the real one does). Run by
tests/test_m10_ts2.py with the policy interpreter; CUDA hidden, no simulator.

  python m10_ts2_drive.py <run_dir> <scenario>        records to <run_dir>/record; prints one JSON line"""
import collections
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

RUN, SCENARIO = Path(sys.argv[1]), sys.argv[2]
OUT = RUN / "record"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import m10_ts2_score as SC  # noqa: E402

SCRIPTS = {                                                    # stage, official success step, one entry per call
    "prep_abstain": ("S2_prep", None, ["decline"] * 11),
    "s2_abstain": ("S2", None, ["decline"] * 11),
    "s2_move": ("S2", None, ["move:30"] * 3 + ["decline"] * 8),
    "s2_completed": ("S2", None, ["move_complete:30"] + ["decline"] * 10),
    "s2_success": ("S2", 450, ["decline"] * 11),
    "s2_success_in_call": ("S2", 120, ["move:50"]),
    "s2_budget": ("S2", None, ["move:300", "move:300"] + ["decline"] * 9),
}
STAGE, SUCCESS_AT, SCRIPT = SCRIPTS[SCENARIO]
CHUNK, OPEN_EVERY = 50, 60
OUT.mkdir(parents=True, exist_ok=True)
ITEM = {"opaque": "case_01", "seed": 14001}
with open(RUN / "case_01.jsonl", "w") as f:
    for k in range(1, SC.T + 1):
        a = [0.0] * 14
        a[0], a[6], a[13] = -2.0, 1.0 if k % 30 < 5 else 0.0, 1.0       # recorded (replayed) actions, with gripper openings
        f.write(json.dumps({"step": k, "action": a}) + "\n")
PLAN = SC.plans([ITEM], "F", RUN, "/nonexistent/program.py", stage=STAGE)[0]


class RemoteVectorEnv:
    def __init__(self):
        self.state = np.zeros(14, np.float32)

    def reset(self, *a, **kw):
        self.state[:], self.n = 0, 0
        return self.obs(), {}

    def step(self, actions):
        self.state, self.n = np.asarray(actions, np.float32).reshape(14).copy(), self.n + 1
        ok = np.full(1, SUCCESS_AT is not None and self.n >= SUCCESS_AT)
        return self.obs(), np.zeros(1), ok, np.array([self.n >= 1200]), {"is_success": ok}

    def call(self, name, *a, **kw):
        return ("turn the switch",)

    def obs(self):
        return {"observation.state": self.state[None].copy(), "observation.images.head_camera": np.zeros((1, 8, 8, 3), np.uint8)}


class PI05Policy:
    def __init__(self):
        self._action_queue, self.predicted_at = collections.deque(), []

    def select_action(self, batch):
        if not self._action_queue:
            t0 = int(batch["step"])
            self.predicted_at.append(t0)
            for k in range(CHUNK):
                a = np.zeros(14, np.float32)
                a[0] = t0 + k + 1
                a[6] = 1.0 if (t0 + k + 1) % OPEN_EVERY in range(1, 11) else 0.0
                self._action_queue.append(torch.tensor(a)[None])
        return self._action_queue.popleft()

    def predict_action_chunk(self, *a, **k):
        raise AssertionError("not used")


def stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


for n in ("lerobot", "lerobot.env_server", "lerobot.policies", "lerobot.policies.pi05"):
    stub(n)
stub("lerobot.env_server.client", RemoteVectorEnv=RemoteVectorEnv)
stub("lerobot.policies.pi05.modeling_pi05", PI05Policy=PI05Policy)
os.environ.update(M0_RECORD_DIR=str(OUT), M0_FRAME_EVERY="100000", M1B2B_PLAN=json.dumps([PLAN]),
                  M3_CFG=json.dumps({"task": SC.TASK, "relation": "switched", "release_index_n": 1, "settle_window": 5, "persist": 5, "max_interventions": 6,
                                     "episode_steps": SC.EPISODE_STEPS, "priv_dir": str(OUT), "rt_dir": str(OUT), "cap_work_dir": str(RUN / "cap"),
                                     "capability_source": "/nonexistent/program.py"}))
import m10_ts2_client as CL  # noqa: E402

REC = CL.REC
REC._rt_line = lambda s: (REC._cap.__setitem__("hdr", {"robot_base_pose": {"left": [0.0] * 7}}), {"step": s})[1]
REC._oracle = lambda s: {"status": "unavailable"}
REC._RT.observation_record = lambda *a, **k: {"step": a[0]}
REC._RT.history_record = lambda *a, **k: {"trigger": a[4]}
REC._cap_obs = lambda: ({"step": REC._st["step"]}, REC._split(REC._st["last_obs"])[1])


class Runner:
    """Scripted stand-in for scale001_m3_runtime.CapabilityRunner (start / query / _end / close, log fields, and the
    obs/history.npz and obs/obs.npz files the real runner writes at start and at each query)."""
    script, calls = list(SCRIPT), []

    def __init__(self, src, work_dir, base_pose):
        self.dir, self.log, self.inv = Path(work_dir), [], None
        (self.dir / "obs").mkdir(parents=True, exist_ok=True)

    def _end(self, why, detail=""):
        self.inv["end"] = {"why": why, "detail": detail}
        self.log.append(self.inv)
        self.inv = None
        return {"ok": False, "end": why, "detail": detail}

    def start(self, instruction, history):
        self.what = Runner.script.pop(0) if Runner.script else "decline"
        Runner.calls.append({"step": REC._st["step"], "what": self.what})
        np.savez(self.dir / "obs/history.npz", trigger_step=np.asarray(history["trigger"]["trigger_step"]))
        self.inv, self.n = {"steps": 0, "calls": 0, "decisions": [], "compute_s": 0.0}, 0
        return {"ok": True}

    def query(self, obs, state, remaining):
        np.savez(self.dir / "obs/obs.npz", step=np.asarray(obs["step"]))
        self.inv["calls"] += 1
        kind, _, k = self.what.partition(":")
        if kind == "decline":
            self.inv["decisions"].append({"status": "abstain", "evidence": "nothing to do"})
            return {"actions": None, **self._end("abstain", "nothing to do")}
        if self.n:
            st = "completed" if kind == "move_complete" else "handoff"
            self.inv["decisions"].append({"status": st, "evidence": "left wrist image changed after the motion"})
            return {"actions": None, **self._end(st, "done")}
        self.n += 1
        a = np.repeat(np.asarray(state, np.float32)[None], int(k), 0)
        a[:, 0] = -1.0
        a[:, 6] = a[:, 13] = 1.0                                # it opens both grippers: must not create a trigger
        self.inv["steps"] += len(a)
        self.inv["decisions"].append({"status": "continue", "evidence": "moving"})
        return {"actions": a, "status": "continue", "evidence": "moving", "end": None}

    def close(self):
        if self.inv is not None:
            self._end("episode_end")


REC._RT.CapabilityRunner = Runner

env, pol = RemoteVectorEnv(), PI05Policy()
obs, _ = env.reset(seed=[ITEM["seed"]])
for t in range(1300):
    a = pol.select_action({"step": t, **obs})
    obs, *_ = env.step(a.numpy())
    if REC._st["f"] is None:
        break
REC._close_episode("end")
ep = json.loads(open(OUT / "episodes.jsonl").readline())
d = OUT / f"ep{ep['episode']:02d}_seed{ep['seed']}"
steps = [json.loads(x) for x in open(d / "steps.jsonl") if "action" in x]
print(json.dumps({"closed_by": ep["closed_by"], "steps": ep["steps"], "success": ep["success_signal_seen"], "calls": Runner.calls, "invocations": ep["capability"]["invocations"],
                  "candidates": ep["trigger_candidates"], "sources": [r.get("source") for r in steps], "first_actions": [r["action"][0] for r in steps[:SC.T + 1]],
                  "calling_log": [json.loads(x) for x in open(OUT / "calling.jsonl")], "schedule": [json.loads(x) for x in open(OUT / "ts_schedule.jsonl")],
                  "trigger_inputs": sorted(os.listdir(d / "trigger_inputs")) if (d / "trigger_inputs").is_dir() else None}, default=str))
