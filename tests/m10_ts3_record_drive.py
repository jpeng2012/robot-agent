"""Real recorder + real lerobot environment-server handlers, with a lost reply (turn 93; adapted from the Codex audit's reproduction
/tmp/ddce_s3_record_driver.py). The S3 harness client's recorder stack (m10_ts3_client -> m10_ts2_client -> ... ->
scale001_eval_recorder_m4) wraps lerobot's RemoteVectorEnv; the server side is lerobot's own _Session.handle over a local physics
stub that writes the privileged row BEFORE the reply, as scale001_priv_recorder_b2b does. The transport query raises the real
"Zenoh query deadline expired" TimeoutError at the chosen request, the client's finally runs as in m10_ts3_client.py, and the
launch is classified by m10_ts3.classify (the shared validator). CPU only, no simulator, no GPU, no network.

  policy-venv/bin/python -B m10_ts3_record_drive.py <tmp> nonterminal|server_success|acknowledged_then_timeout   prints one JSON line
nonterminal               server processed step 24 (no success); its reply was lost       -> engineering, retry 14100
server_success            server reached success at step 24; its reply was lost           -> stop for review (never retried)
acknowledged_then_timeout the client received success at step 23; the next reset failed  -> engineering, 14100 kept official"""
import json
import os
import sys
import traceback
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_ts3 as S  # noqa: E402

root, case = Path(sys.argv[1]), sys.argv[2]
lab = "ts3r3_A1"
run = root / lab
plan = S.plans("A", 0)[:2]
seed = plan[0]["env_seed"]
instr = S.instructions()[seed]
os.environ.update(M0_RECORD_DIR=str(run / "record"), M1B2B_PLAN=json.dumps(plan), M0_FRAME_EVERY="100000",
                  M3_CFG=json.dumps(dict(task=S.TASK, relation="switched", episode_steps=1200, priv_dir=str(run / "privileged"), rt_dir=str(run / "rt"),
                                         cap_work_dir=str(run / "cap"), capability_source=plan[0]["capability"])))
from lerobot.env_server import client as CLI  # noqa: E402
from lerobot.env_server import server as SRV  # noqa: E402
from lerobot.env_server.client import EnvClient, RemoteVectorEnv  # noqa: E402
from lerobot.env_server.server import _Session  # noqa: E402

import m10_ts3_client as SCLI  # noqa: E402

R = SCLI.REC
pv = run / "privileged" / f"priv_turn_switch_seed{seed}_ep00.jsonl"
pv.parent.mkdir(parents=True)
success_at = {"nonterminal": None, "server_success": 24, "acknowledged_then_timeout": 23}[case]


class LocalPhysics:
    num_envs = 1

    def reset(self, seed):
        if seed == [plan[1]["env_seed"]]:
            return
        self.n = 0
        pv.write_text(json.dumps({"kind": "header", "seed": seed[0]}) + "\n")
        self._record()

    def step(self, actions):
        self.n += 1
        self._record()

    def _record(self):
        success = self.n == success_at
        with pv.open("a") as f:                                  # written and flushed before the reply, as the privileged recorder
            f.write(json.dumps({"step": self.n, "is_success": success if self.n else None}) + "\n")
        obs = {"observation.state": np.zeros((1, 14), dtype=np.float32), **{f"observation.images.{c}": np.zeros((1, 8, 8, 3), dtype=np.uint8) for c in R._RT.CAMS}}
        self.latest = SimpleNamespace(obs=obs, task=[instr], reward=np.zeros(1), terminated=np.array([success]), truncated=np.array([False]),
                                      info=lambda: {"is_success": np.array([success])})


session = object.__new__(_Session)
session.env, session.failure, session.generation = LocalPhysics(), None, 0
client = object.__new__(EnvClient)
client._lock, client.session_id, client.descriptor, client.failed = RLock(), "test", object(), False
client.instance_id, client.deployment = "fake", "robotwin"
client.generation, client.num_envs, client.timeout_s, client.setup_timeout_s = 0, 1, 120, 120
env = object.__new__(RemoteVectorEnv)
env.client, env.num_envs = client, 1
rt = run / "rt"
rt.mkdir()
(rt / f"rt_turn_switch_seed{seed}_ep00.jsonl").write_text("{}\n" + "".join(json.dumps(dict(                       # the runtime sidecar rows the recorder reads
    step=i, qpos_measured=[0] * 12, gripper_cmd=[0, 0], gripper_measured=[0, 0], finger_m=[0, 0], tcp_pose={"left": [0] * 7, "right": [0] * 7},
    cameras={c: {"intrinsic_cv": [], "extrinsic_cv": [], "cam2world_gl": []} for c in R._RT.CAMS})) + "\n" for i in range(1, 25)))


def query(key, k, body, timeout, expected):
    op = key.rsplit("/", 1)[-1]
    result = session.handle(op, body)
    lost = (op == "step" and case != "acknowledged_then_timeout" and session.env.n == 24) or (op == "reset" and session.generation == 2)
    if lost:
        raise TimeoutError("Zenoh query deadline expired for x/" + op)
    return result


client._query = query
R.event(kind="evaluator_start", derived="m10_ts3_client")
rc = 0
try:
    with (patch.object(SRV, "encode_step_result", lambda result: result), patch.object(SRV, "_checked_actions", lambda action, env: action),
          patch.object(CLI, "decode_step_result", lambda result: result), patch.object(CLI, "validate_result")):
        env.reset(seed=[0])
        for _ in range(23 if case == "acknowledged_then_timeout" else 24):
            env.step(np.zeros((1, 14)))
        env.reset(seed=[1])
except TimeoutError:
    (run / "eval.log").write_text(traceback.format_exc())       # the uncaught exception's traceback, as Python prints it
    rc = 1
finally:
    R._close_episode("evaluator exit")                           # m10_ts3_client.py's finally
    R.event(kind="evaluator_exit")
(run / "markers.txt").write_text(f"1 eval_exit={rc}\n")
S.RUNS = root
c = S.classify(lab, plan, {"rc": rc, "cleanup": {"container_removed": True, "clients_left": []}})
print(json.dumps({"case": case, "client_failed": client.failed, "summaries": [(e["seed"], e["steps"], e["closed_by"]) for e in S.TS.episodes(run)],
                  "state": c["state"], "why": c["why"], "statuses": c["statuses"], "retry_seed": c.get("retry_seed"),
                  "rerun": [p["env_seed"] for p in c.get("rerun", [])]}))
