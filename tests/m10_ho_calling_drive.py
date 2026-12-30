"""Drives the FROZEN M4 recorder through scale001_eval_recorder_m10ho on CPU, with stand-ins for the simulator client, for
pi0.5 (an action queue refilled in chunks, as lerobot's PI05Policy.select_action does) and for the sandboxed program
(a scripted CapabilityRunner). Run by tests/test_m10_ho_calling.py with the policy interpreter; CUDA hidden, no simulator.

  python m10_ho_calling_drive.py <out_dir> <scenario>        prints one JSON line"""
import collections
import json
import os
import sys
import types

import numpy as np
import torch

OUT, SCENARIO = sys.argv[1], sys.argv[2]
SCRIPTS = {                                                    # one entry per call: what the program does
    "decline": ["decline"] * 9,
    "move": ["move:30", "move:30", "move:30"],
    "partial": ["move_then_reject:20", "decline"],
    "failed_start": ["load_error", "decline", "decline"],
    "mixed": ["decline", "move:30", "decline", "move:30", "decline"],
    "none": [],                                                # arm A: pi0.5 alone
    "old_rule": ["decline"] * 9,                               # a plan without "calling": the M4-RC / frozen rule, unchanged
    "prefix_none": [],                                         # continuation scoring: recorded prefix to T, then pi0.5 alone (baseline)
    "prefix_decline": ["decline"] * 9,                         # ... then a program that only declines
    "prefix_move": ["move:30", "move:30", "move:30"],          # ... then a program that moves the robot
    "prefix_success": ["move:100"],                            # turn 67 (audit F2): the task succeeds (step SUCCESS_AT) during the program's chunk
    "prefix_overrun": ["move:300"],                            # ... a chunk longer than the budget left (the stand-in does not check it): cut at T + BUDGET
    "prefix_error": ["move_then_reject:20"],                   # ... the program moves, then its next chunk is rejected: an actual error
}
SUCCESS_AT = 145 if SCENARIO == "prefix_success" else None
PREFIX_T, BUDGET = 125, 200                                    # recorded openings at steps 30 (trigger 35, inside the prefix) and 120 (trigger 125 = T)
PLAN = {"env_seed": 1, "policy_seed": 0, "rollout": 1, "arm": "A" if SCENARIO in ("none", "prefix_none") else "F", **({} if SCENARIO == "old_rule" else {"calling": "m10ho"})}
if SCENARIO.startswith("prefix_"):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "prefix.jsonl"), "w") as f:
        for k in range(1, PREFIX_T + 1):
            a = [0.0] * 14
            a[0] = -2.0                                         # marks a recorded (replayed) action in the trace
            a[6] = 1.0 if 30 <= k < 45 or k >= 120 else 0.0
            f.write(json.dumps({"step": k, "action": a}) + "\n")
    PLAN.update(replay={"steps": os.path.join(OUT, "prefix.jsonl"), "until": PREFIX_T}, budget_after_trigger=BUDGET)
CHUNK, EP_STEPS, OPEN_EVERY = 50, 900, 60                     # pi0.5 stand-in opens a gripper every OPEN_EVERY steps


# ------------------------------------------------------------------ stand-ins for lerobot (never imported here)
class RemoteVectorEnv:
    def __init__(self):
        self.state = np.zeros(14, np.float32)

    def reset(self, *a, **kw):
        self.state[:], self.n = 0, 0
        return self.obs(), {}

    def step(self, actions):
        self.state, self.n = np.asarray(actions, np.float32).reshape(14).copy(), self.n + 1
        ok = np.full(1, SUCCESS_AT is not None and self.n >= SUCCESS_AT)      # the official success terminates the episode
        return self.obs(), np.zeros(1), ok, np.zeros(1, bool), {"is_success": ok}

    def call(self, name, *a, **kw):
        return ("hand over the block",)

    def obs(self):
        return {"observation.state": self.state[None].copy(), "observation.images.head_camera": np.zeros((1, 8, 8, 3), np.uint8)}


class PI05Policy:
    """Each chunk is CHUNK actions predicted at one step; the left gripper opens on steps that are multiples of OPEN_EVERY
    (and closes 10 steps later), so pi0.5 creates runtime triggers by itself."""

    def __init__(self):
        self._action_queue, self.predicted_at, self.t = collections.deque(), [], 0

    def select_action(self, batch):
        if not self._action_queue:
            t0 = int(batch["step"])
            self.predicted_at.append(t0)
            for k in range(CHUNK):
                a = np.zeros(14, np.float32)
                a[0] = t0 + k + 1                               # the step this action was planned for
                a[6] = 1.0 if (t0 + k + 1) % OPEN_EVERY in range(1, 11) else 0.0
                self._action_queue.append(torch.tensor(a)[None])
        return self._action_queue.popleft()

    def predict_action_chunk(self, *a, **k):                   # wrapped by the recorder; never called here (it would synchronize CUDA)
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

os.environ.update(M0_RECORD_DIR=OUT, M0_FRAME_EVERY="100000", M1B2B_PLAN=json.dumps([PLAN]),
                  M3_CFG=json.dumps({"task": "handover_block", "relation": "on_target", "release_index_n": 1, "settle_window": 5, "persist": 5, "max_interventions": 6,
                                     "episode_steps": EP_STEPS, "priv_dir": OUT, "rt_dir": OUT, "cap_work_dir": OUT, "capability_source": "/nonexistent/program.py"}))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import scale001_eval_recorder_m10ho as HO  # noqa: E402

REC = HO.REC
# helpers that read the server's sidecar and privileged files, which do not exist here; the logic under test does not depend on them
REC._rt_line = lambda s: (REC._cap.__setitem__("hdr", {"robot_base_pose": {"left": [0.0] * 7}}), {"step": s})[1]
REC._oracle = lambda s: {"status": "unavailable"}
REC._RT.observation_record = lambda *a, **k: {"step": a[0]}
REC._RT.history_record = lambda *a, **k: {}
REC._cap_obs = lambda: ({"step": REC._st["step"]}, REC._split(REC._st["last_obs"])[1])


class Runner:
    """Scripted stand-in for scale001_m3_runtime.CapabilityRunner: same start / query / _end / close contract and log fields."""
    script, calls, remaining = list(SCRIPTS[SCENARIO]), [], []

    def __init__(self, *a):
        self.log, self.inv = [], None

    def _end(self, why, detail=""):
        self.inv["end"] = {"why": why, "detail": detail}
        self.log.append(self.inv)
        self.inv = None
        return {"ok": False, "end": why, "detail": detail}

    def start(self, instruction, history):
        self.what = Runner.script.pop(0) if Runner.script else "decline"
        Runner.calls.append({"step": REC._st["step"], "what": self.what})
        self.inv, self.n = {"steps": 0, "calls": 0, "decisions": [], "compute_s": 0.0}, 0
        return self._end("load_error", "x") if self.what == "load_error" else {"ok": True}

    def query(self, obs, state, remaining):
        Runner.remaining.append(int(remaining))
        self.inv["calls"] += 1
        kind, _, k = self.what.partition(":")
        if kind == "decline" or (kind == "move" and self.n):
            return {"actions": None, **self._end("abstain", "nothing to do")}
        if kind == "move_then_reject" and self.n:
            return {"actions": None, **self._end("rejected_action", "bad chunk")}
        self.n += 1
        a = np.repeat(np.asarray(state, np.float32)[None], int(k), 0)
        a[:, 0] = -1.0                                          # marks the program's actions in the trace
        a[:, 6] = a[:, 13] = 1.0                                # it opens both grippers: must not create a trigger
        self.inv["steps"] += len(a)
        return {"actions": a, "status": "continue", "evidence": "", "end": None}

    def close(self):
        if self.inv is not None:
            self._end("episode_end")


REC._RT.CapabilityRunner = Runner

env, pol = RemoteVectorEnv(), PI05Policy()
obs, _ = env.reset(seed=[0])
trace = []
for t in range(EP_STEPS):
    queue_before = [float(x[0, 0]) for x in pol._action_queue]
    a = pol.select_action({"step": t, **obs})
    executed = REC._cap["next"] if REC._cap["next"] is not None else a.numpy()[0]
    trace.append({"step": t + 1, "planned_for": float(np.asarray(executed).reshape(14)[0]), "queue_before": queue_before[:3]})
    obs, *_ = env.step(a.numpy())
    if REC._st["f"] is None:                                    # the episode was ended by the recorder (budget)
        break
REC._close_episode("end")
ep = json.loads(open(os.path.join(OUT, "episodes.jsonl")).readline())
d = os.path.join(OUT, f"ep{ep['episode']:02d}_seed{ep['seed']}")
print(json.dumps({"calls": Runner.calls, "invocations": ep["capability"]["invocations"], "candidates": ep["trigger_candidates"], "predicted_at": pol.predicted_at, "trace": trace,
                  "calling_log": [json.loads(x) for x in open(os.path.join(OUT, "calling.jsonl"))], "max_invocations_frozen": REC._RT.BOUNDS["max_invocations"], "remaining": Runner.remaining,
                  "closed_by": ep["closed_by"], "steps": ep["steps"], "sources": [json.loads(x).get("source") for x in open(os.path.join(d, "steps.jsonl")) if "action" in x],
                  "frames": sorted(os.listdir(os.path.join(d, "frames"))) if os.path.isdir(os.path.join(d, "frames")) else []}, default=str))
