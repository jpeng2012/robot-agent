"""E0 through the REAL recorder chain (turn 99; adapted from tests/m10_ts3_record_drive.py). The frozen launcher's client
(m10_ts3_client -> m10_ts2_client -> m10_ts_client -> scale001_eval_recorder_m10ho -> ... -> scale001_eval_recorder_m4) wraps
lerobot's RemoteVectorEnv for ONE plain E0 plan entry (arm A, no calling rule, no "ts" entry) with the task open_microwave; the
server side is lerobot's own _Session.handle over a local stub that writes a microwave privileged row BEFORE the reply (three-joint
variant, the door among two knobs). The launch is then read by the shared classifier and E0's door label. CPU only.

  policy-venv/bin/python -B m10_mw_e0_record_drive.py <tmp> success|failure_lost_reply     prints one JSON line
success             the door passes the official threshold at step 30; the client receives success  -> complete, label agrees
failure_lost_reply  the reply to step 24 is lost (Zenoh deadline)                                  -> engineering, zero official"""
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
sys.path.insert(0, str(ROOT / "tests"))
import m10_mw_e0 as E  # noqa: E402
import m10_mw_e0_fixtures as MF  # noqa: E402

root, case = Path(sys.argv[1]), sys.argv[2]
run = root / E.LABEL
plan = E.plans(E.SEEDS)[:1]
seed = plan[0]["env_seed"]
instr = "Use the left arm to open the microwave."
V = E.configure()
os.environ.update(M0_RECORD_DIR=str(run / "record"), M1B2B_PLAN=json.dumps(plan), M0_FRAME_EVERY="100000",
                  M3_CFG=json.dumps({**V.CFG, "priv_dir": str(run / "privileged"), "rt_dir": str(run / "rt"), "cap_work_dir": str(run / "cap"),
                                     "capability_source": V.V3}))
from lerobot.env_server import client as CLI  # noqa: E402
from lerobot.env_server import server as SRV  # noqa: E402
from lerobot.env_server.client import EnvClient, RemoteVectorEnv  # noqa: E402
from lerobot.env_server.server import _Session  # noqa: E402

import m10_ts3_client as SCLI  # noqa: E402

R = SCLI.REC
pv = run / "privileged" / f"priv_{E.TASK}_seed{seed}_ep00.jsonl"
pv.parent.mkdir(parents=True)
HDR = MF.header("7167", seed)
OPEN_AT = 30


class LocalPhysics:
    num_envs = 1

    def reset(self, seed):
        self.n = 0
        pv.write_text(json.dumps(HDR) + "\n")
        self._record()

    def step(self, actions):
        self.n += 1
        self._record()

    def _record(self):
        angle = round(min(MF.THR + 0.02, (MF.THR + 0.02) * self.n / OPEN_AT) if case == "success" else 0.0, 6)
        success = angle >= HDR["articulations"][0]["limits"][0][1] * 0.6          # the official formula
        with pv.open("a") as f:                                  # written and flushed before the reply, as the privileged recorder
            f.write(json.dumps(MF.row(self.n, success if self.n else None, angle, HDR, (("fl_link7", "link_0"),) if self.n > 10 else ())) + "\n")
        obs = {"observation.state": np.zeros((1, 14), dtype=np.float32), **{f"observation.images.{c}": np.zeros((1, 8, 8, 3), dtype=np.uint8) for c in R._RT.CAMS}}
        self.latest = SimpleNamespace(obs=obs, task=[instr], reward=np.zeros(1), terminated=np.array([bool(success)]), truncated=np.array([False]),
                                      info=lambda: {"is_success": np.array([bool(success)])})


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
(rt / f"rt_{E.TASK}_seed{seed}_ep00.jsonl").write_text("{}\n" + "".join(json.dumps(dict(
    step=i, qpos_measured=[0] * 12, gripper_cmd=[0, 0], gripper_measured=[0, 0], finger_m=[0, 0], tcp_pose={"left": [0] * 7, "right": [0] * 7},
    cameras={c: {"intrinsic_cv": [], "extrinsic_cv": [], "cam2world_gl": []} for c in R._RT.CAMS})) + "\n" for i in range(1, 40)))


def query(key, k, body, timeout, expected):
    op = key.rsplit("/", 1)[-1]
    result = session.handle(op, body)
    if op == "step" and case == "failure_lost_reply" and session.env.n == 24:
        raise TimeoutError("Zenoh query deadline expired for x/" + op)
    return result


client._query = query
R.event(kind="evaluator_start", derived="m10_ts3_client")
rc, steps_sent = 0, 0
try:
    with (patch.object(SRV, "encode_step_result", lambda result: result), patch.object(SRV, "_checked_actions", lambda action, env: action),
          patch.object(CLI, "decode_step_result", lambda result: result), patch.object(CLI, "validate_result")):
        env.reset(seed=[0])
        for _ in range(OPEN_AT if case == "success" else 24):
            env.step(np.zeros((1, 14)))
            steps_sent += 1
except TimeoutError:
    (run / "eval.log").write_text(traceback.format_exc())       # the uncaught exception's traceback, as Python prints it
    rc = 1
else:
    (run / "eval.log").write_text("INFO End of eval\n")
finally:
    R._close_episode("evaluator exit")                           # the client's finally
    R.event(kind="evaluator_exit")
(run / "markers.txt").write_text(f"1 eval_exit={rc}\n")
import m10_ts3_outcome as OC  # noqa: E402

ins = {seed: instr}
with E.task_records():
    snap = OC.Snapshot(run)
    c = OC.classify(snap, plan, ins, {"rc": rc, "cleanup": {"container_removed": True, "clients_left": []}})
    prow, _ = snap.jsonl(pv)
    summ, _ = snap.jsonl(run / "record/episodes.jsonl")
body = prow[1:-1] if prow[-1].get("kind") == "trailer" else prow[1:]
lab = E.label(prow[0], body, c["statuses"][0] == "official_success") if c["official"] else None
print(json.dumps({"case": case, "state": c["state"], "why": c["why"], "statuses": c["statuses"], "official": c["official"], "retry_refusal": E.retry_refusal(c, {"retry": None}),
                  "summary": [{k: e.get(k) for k in ("seed", "steps", "closed_by", "success_signal_seen", "instruction")} | {"plan_keys": sorted(e["plan"]), "calls": e["capability"]["invocations"]}
                              for e in summ],
                  "sources": sorted({r.get("source") for r in snap.jsonl(run / f"record/ep00_seed{seed}/steps.jsonl")[0] if r.get("step")}),
                  "calling_rows": len(snap.jsonl(run / "record/calling.jsonl")[0]), "ts_log": (run / "record/ts_schedule.jsonl").read_text() if (run / "record/ts_schedule.jsonl").exists() else None,
                  "label": lab and {k: lab[k] for k in ("label_ok", "agrees_with_official", "first_open_row", "class")}, "door": lab and lab["door"],
                  "variant": lab and E.variant(lab["door"])}, default=str))
