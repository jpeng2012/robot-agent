"""Drives the FROZEN M4 recorder through m10_e2_client (over scale001_eval_recorder_m10ho) on CPU with stand-ins for the
simulator client (it also writes the privileged record the trusted monitor reads) and for pi0.5. The transition program is the
REAL generated program, run by the REAL runtime (sandbox, validate_chunk). Run by tests/test_m10_e2.py with the policy
interpreter; CUDA hidden, no simulator.

  python m10_e2_drive.py <out_dir> <scenario>        prints one JSON line
Scenarios: A, B, B_lost (block tips over at the 5th transition step), B_lying (block lying at T), B_reject (the runtime's
per-step limit lowered to 0.05 rad, so the first chunk is rejected), B_gap (privileged row missing at the 3rd transition step)."""
import collections
import json
import math
import os
import sys
import types

import numpy as np
import torch

OUT, SCENARIO = sys.argv[1], sys.argv[2]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import m10_e2 as E2  # noqa: E402

REF = E2.ref("ho_3116")
Q = REF["state_at_T"]
T, END_AT, SEED, TASK = 60, 160, 3116, E2.HO
COND = "A" if SCENARIO == "A" else "B"
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "prefix.jsonl"), "w") as f:
    for k in range(1, T + 1):
        f.write(json.dumps({"step": k, "action": Q}) + "\n")
PLAN = {"env_seed": SEED, "policy_seed": 0, "rollout": 1, "arm": "A", "situation": "ho_3116", "replay": {"steps": os.path.join(OUT, "prefix.jsonl"), "until": T},
        "e2": {"task": TASK, "condition": COND, "handback_step": T, "end_at": END_AT}, **({"capability": str(E2.program_path(TASK))} if COND == "B" else {})}
CHUNK = 50
UP, LYING = [1.0, 0.0, 0.0, 0.0], [math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0]


class RemoteVectorEnv:
    def __init__(self):
        self.state = np.zeros(14, np.float32)

    def _priv(self, row):
        with open(os.path.join(OUT, f"priv_{TASK}_seed{SEED}_ep00.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")

    def reset(self, *a, **kw):
        self.state[:], self.n, self.tstep = 0, 0, 0
        self._priv({"kind": "header", "task": TASK, "task_entities": {"box": ["PhysxRigidDynamicComponent"]}, "finger_links": {"left": ["fl_link7", "fl_link8"], "right": ["fr_link7", "fr_link8"]}})
        return self.obs(), {}

    def step(self, actions):
        self.state, self.n = np.asarray(actions, np.float32).reshape(14).copy(), self.n + 1
        moving = self.n > T and abs(float(self.state[5]) - Q[5]) > 1e-6
        self.tstep += int(moving)
        lying = (SCENARIO == "B_lying" and self.n <= T + 1) or (SCENARIO == "B_lost" and self.tstep >= 5)
        if not (SCENARIO == "B_gap" and self.tstep == 3):
            self._priv({"step": self.n, "objects": {"box": [0.0, 0.0, 0.85] + (LYING if lying else UP)}, "contacts": [["box", "fl_link6", 0.1]],
                        "gripper_fingers_measured": {"left": [{"joint": "fl_joint7", "qpos": 0.04}], "right": [{"joint": "fr_joint7", "qpos": 0.04}]},
                        "wrist_cameras": {"left_camera": [0.0] * 7}})
        return self.obs(), np.zeros(1), np.zeros(1, bool), np.zeros(1, bool), {"is_success": np.zeros(1, bool)}

    def call(self, name, *a, **kw):
        return ("hand over the block",)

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
                a = np.asarray(Q, np.float32).copy()
                a[0] = Q[0] + 0.001 * (k + 1)                   # pi0.5 stand-in: small motions of joint 0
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
                  M3_CFG=json.dumps({"task": TASK, "relation": "on_target", "release_index_n": 1, "settle_window": 5, "persist": 5, "max_interventions": 6,
                                     "episode_steps": 1200, "priv_dir": OUT, "rt_dir": OUT, "cap_work_dir": os.path.join(OUT, "cap"), "capability_source": str(E2.ABSTAIN)}))
import m10_e2_client as CL  # noqa: E402

REC = CL.REC
REC._rt_line = lambda s: (REC._cap.__setitem__("hdr", {"robot_base_pose": REF["robot_base_pose"]}), {"step": s})[1]
REC._oracle = lambda s: {"status": "unavailable"}
REC._RT.history_record = lambda *a, **k: {"instruction": "x"}
REC._cap_obs = lambda: ({"step": np.asarray(REC._st["step"]), "joint_cmd": np.asarray(REC._split(REC._st["last_obs"])[1], np.float64)}, REC._split(REC._st["last_obs"])[1])
if SCENARIO == "B_reject":
    REC._RT.BOUNDS["max_arm_step_rad"] = 0.05

env, pol = RemoteVectorEnv(), PI05Policy()
obs, _ = env.reset(seed=[0])
for t in range(1300):
    a = pol.select_action({"step": t, **obs})
    obs, *_ = env.step(a.numpy())
    if REC._st["f"] is None:
        break
REC._close_episode("end")
ep = json.loads(open(os.path.join(OUT, "episodes.jsonl")).readline())
d = os.path.join(OUT, f"ep{ep['episode']:02d}_seed{ep['seed']}")
steps = [json.loads(x) for x in open(os.path.join(d, "steps.jsonl")) if "action" in x]
print(json.dumps({"closed_by": ep["closed_by"], "steps": ep["steps"], "invocations": ep["capability"]["invocations"], "predicted_at": pol.predicted_at,
                  "sources": [r["source"] for r in steps], "actions": [r["action"] for r in steps], "e2": [json.loads(x) for x in open(os.path.join(OUT, "e2.jsonl"))],
                  "q": Q, "T": T, "end_at": END_AT}, default=str))
