"""Drives the FROZEN M4 recorder through m10_ts_client (over scale001_eval_recorder_m10ho) on CPU with stand-ins for the
simulator client and for pi0.5. Run by tests/test_m10_ts_s1.py with the policy interpreter; CUDA hidden, no simulator.

  python m10_ts_drive.py <out_dir> <scenario>        prints one JSON line
Scenarios: S1_fail (never succeeds; truncated at 1,200), S1_success250 (official success at step 250), S1b (replay of
recorded actions 1..100, ended at step 100)."""
import collections
import json
import os
import sys
import types

import numpy as np
import torch

OUT, SCENARIO = sys.argv[1], sys.argv[2]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import m10_ts_s1 as TS  # noqa: E402

SEED, TASK, CHUNK = 14003, TS.TASK, 50
SUCC_AT = 250 if SCENARIO == "S1_success250" else None
os.makedirs(OUT, exist_ok=True)
REPLAY = [[0.01 * (k % 7)] * 6 + [0.0] + [0.0] * 6 + [1.0] for k in range(1, 101)]
if SCENARIO == "S1b":
    with open(os.path.join(OUT, "recorded_steps.jsonl"), "w") as f:
        f.write(json.dumps({"step": 0, "state": [0.0] * 14}) + "\n")
        for k, a in enumerate(REPLAY, 1):
            f.write(json.dumps({"step": k, "action": a}) + "\n")
    PLAN = {"env_seed": SEED, "policy_seed": 0, "rollout": 1, "arm": "A", "replay": {"steps": os.path.join(OUT, "recorded_steps.jsonl"), "until": 100},
            "ts": {"stage": "S1b", "end_at": 100, "source_episode": 3, "source_success": False}}
else:
    PLAN = TS.plans_s1([SEED])[0]


class RemoteVectorEnv:
    def __init__(self):
        self.state = np.zeros(14, np.float32)

    def reset(self, *a, **kw):
        self.state[:], self.n = 0, 0
        return self.obs(), {}

    def step(self, actions):
        self.state, self.n = np.asarray(actions, np.float32).reshape(14).copy(), self.n + 1
        succ = SUCC_AT is not None and self.n == SUCC_AT
        trunc = self.n >= 1200
        return self.obs(), np.zeros(1), np.array([succ]), np.array([trunc]), {"is_success": np.array([succ])}

    def call(self, name, *a, **kw):
        return ("turn the switch",)

    def obs(self):
        return {"observation.state": self.state[None].copy(), "observation.images.head_camera": np.zeros((1, 8, 8, 3), np.uint8)}


class PI05Policy:
    def __init__(self):
        self._action_queue, self.predicted_at = collections.deque(), []

    def select_action(self, batch):
        if not self._action_queue:
            self.predicted_at.append(int(batch["step"]))
            for k in range(CHUNK):
                a = np.zeros(14, np.float32)
                a[0], a[13] = 0.002 * (k + 1), 1.0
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
os.environ.update(M0_RECORD_DIR=OUT, M0_FRAME_EVERY="100000", M1B2B_PLAN=json.dumps([PLAN]),
                  M3_CFG=json.dumps({"task": TASK, "relation": "switched", "release_index_n": 1, "settle_window": 50, "persist": 5, "max_interventions": 6,
                                     "episode_steps": 1200, "priv_dir": OUT, "rt_dir": OUT, "cap_work_dir": os.path.join(OUT, "cap"), "capability_source": str(TS.ABSTAIN)}))
import m10_ts_client as CL  # noqa: E402

REC = CL.REC
REC._oracle = lambda s: {"status": "unavailable"}

env, pol = RemoteVectorEnv(), PI05Policy()
obs, _ = env.reset(seed=[SEED])
for t in range(1300):
    a = pol.select_action({"step": t, **obs})
    obs, *_ = env.step(a.numpy())
    if REC._st["f"] is None:
        break
REC._close_episode("end")
ep = json.loads(open(os.path.join(OUT, "episodes.jsonl")).readline())
d = os.path.join(OUT, f"ep{ep['episode']:02d}_seed{ep['seed']}")
steps = [json.loads(x) for x in open(os.path.join(d, "steps.jsonl")) if "action" in x]
print(json.dumps({"closed_by": ep["closed_by"], "steps": ep["steps"], "success": ep["success_signal_seen"], "invocations": ep["capability"]["invocations"],
                  "sources": sorted({r["source"] for r in steps}), "actions_first_100": [r["action"] for r in steps[:100]], "replay": REPLAY,
                  "log": [json.loads(x) for x in open(os.path.join(OUT, "ts_schedule.jsonl"))]}, default=str))
