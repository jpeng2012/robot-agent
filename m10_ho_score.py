#!/usr/bin/env python3
"""SCALE001-M10 handover scorer adapter (TRUSTED harness side; policy-venv; never started with an ANTHROPIC* variable).
PREPARED 2026-12-11 (Stage 0), never run yet.

The stacking scorer (scale001_m4r1_scorer.py, unchanged) and its tool host run the handover task once install() has replaced
two of the scorer's module names, which score() and the tool host look up at call time:
  ScenePort  the same port, started on m10_ho_scenes.py (handover_block) instead of the stacking scene tool;
  run_item   one handover item: the candidate runs EXACTLY as in the stacking scorer (CapabilityRunner, observation and
             history records, every chunk validated before it reaches the simulator, the runtime's limits), then the robot
             holds its last command for HOLD steps, then the trusted labels decide.

Item outcome (trusted labels; the candidate and the agent never see them):
  situation from a failed episode ("disrupted")   passed = the task's own check_success() after the hold, no chunk rejected;
      else rejected_action / not_passed. Trusted only (block_state): upright (within UPRIGHT_DEG of vertical) / tilted /
      lying (over 60 degrees) / off_table; never in an agent-facing result, whose counts are taken from the outcome
  situation from a completed episode ("intact")   kept = the block moved < MOVE_M and its tilt changed < KEEP_DEG, no chunk
      rejected; else rejected_action / disturbed
The agent gets per item only that category, how the call ended, the steps used, whether the block was lifted, and the
program's last evidence string."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_m3_runtime as RT  # noqa: E402
import scale001_m4r1_driver as DRV  # noqa: E402
import scale001_m4r1_scorer as SCR  # noqa: E402

HOLD, MOVE_M, LIFT_M, KEEP_DEG, UPRIGHT_DEG, OFF_TABLE_Z = SCR.HOLD, 0.01, SCR.LIFT_M, 10.0, 20.0, 0.70
MOUNTS = SCR.MOUNTS + [("m10_ho_scenes.py", "/m4/m10_ho_scenes.py"), ("m10_ho_fidelity.py", "/m4/m10_ho_fidelity.py")]


class ScenePort(SCR.ScenePort):
    """scale001_m4r1_scorer.ScenePort with the handover scene tool; everything else (labels never reused, GPU ledger, close) as there."""

    def __init__(self, label, kind="scorer"):
        self.dir, self.name, self.kind, self.label = SCR.OUT / label, f"scale001-m4r1-scn-{label}", kind, label
        if self.dir.exists():
            raise SystemExit(f"{self.dir} exists; labels are never reused")
        self.dir.mkdir(parents=True)
        os.chmod(self.dir, 0o777)
        args = ["docker", "run", "-i", "--rm", "--name", self.name, "--network", "none", "--shm-size", "4g", *DRV.GPU_DOCKER]
        for src, dst in MOUNTS:
            args += ["-v", f"{ROOT / src}:{dst}:ro"]
        args += ["-v", f"{RT.URDF}:/m4/robot.urdf:ro", "-v", f"{self.dir}:/out", "lerobot-sim-robotwin:m0-cu128", "python", "/m4/m10_ho_scenes.py", "serve", "/out"]
        self.t0 = time.time()
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(self.dir / "scene_stderr.log", "w"), text=True,
                                  env={k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")})


def outcome(item, L0, L1, rejected):
    moved = float(np.linalg.norm(np.asarray(L1["objects"]["box"][:2]) - np.asarray(L0["objects"]["box"][:2])))
    state = "off_table" if L1["objects"]["box"][2] < OFF_TABLE_Z else "upright" if L1["tilt_deg"] < UPRIGHT_DEG else "lying" if L1["tilt_deg"] > 60 else "tilted"
    if item["kind"] == "disrupted":
        ok = L1["check_success"] and rejected is None
        cat = "rejected_action" if rejected else "passed" if ok else "not_passed"
    else:
        ok = moved < MOVE_M and abs(L1["tilt_deg"] - L0["tilt_deg"]) < KEEP_DEG and rejected is None
        cat = "rejected_action" if rejected else "kept" if ok else "disturbed"
    return bool(ok), cat, moved, state


def construct_item(item):
    """What the trusted harness sends the scene tool to rebuild an item: the pose rebuild's fields, plus, for a prefix rebuild
    (Stage 1R on), the recorded actions up to the trigger and the privileged record at it. Sent only with op "construct"."""
    return {k: item[k] for k in ("id", "seed", "joint_cmd", "objects", "prefix", "expect") if k in item}


def run_item(port, candidate, item, work):
    """One item. Returns (trusted record, agent-facing category record); the loop is scale001_m4r1_scorer.run_item's."""
    c = port(op="construct", item=construct_item(item))
    rec = {"id": item["id"], "kind": item["kind"], "construct_valid": c["valid"], "settle_moved_m": c["settle_moved_m"], "pad_offset_m": c["pad_offset_m"], "fidelity": c.get("fidelity")}
    if not c["valid"]:
        rec["outcome"] = "invalid_construction"
        return rec
    L0 = port(op="labels")
    rec["start"] = {k: L0[k] for k in ("check_success", "tilt_deg", "touching", "grippers_open")}
    hdr, instr = c["header"], item["instruction"]
    runner = RT.CapabilityRunner(candidate, work / item["id"].replace("/", "_"), hdr["robot_base_pose"]["left"])
    hist = RT.history_record(hdr, item["trace"], [], item["events"], {**item["trigger"], "invocation": 1}, instr)
    step, state, rt, obs_path, last = int(item["trigger"]["trigger_step"]), c["state"], c["rt"], c["obs"], None
    zmax, Lk = L0["objects"]["box"][2], L0
    used, end, rejected = 0, None, None
    r = runner.start(instr, hist)
    if not r.get("ok"):
        end = r.get("end")
    while end is None:
        obs = RT.observation_record(step, SCR._load_imgs(port.host_path(obs_path)), state, rt, instr, last)
        d = runner.query(obs, np.asarray(state), SCR.EPISODE_STEPS - step)
        if d.get("actions") is None:
            end = d.get("end") or d.get("status") or "ended"
            if end == "rejected_action":
                rejected = d.get("detail")
            break
        acts = np.asarray(d["actions"], dtype=np.float64)
        s = port(op="step", actions=acts.tolist())
        step, used, state, rt, obs_path, last = step + len(acts), used + len(acts), s["state"], s["rt"], s["obs"], acts[-1]
        Lk = port(op="labels")
        zmax = max(zmax, Lk["objects"]["box"][2])
    inv = runner.log[-1] if runner.log else {}
    runner.close()
    port(op="step", actions=[list(state)] * HOLD)
    L1 = port(op="labels")
    ok, cat, moved, state = outcome(item, L0, L1, rejected)
    lifted = zmax - L0["objects"]["box"][2] > LIFT_M
    rec.update(success=ok, outcome=cat, block_state=state, end=end, steps_used=used, moved_m=round(moved, 4), lifted=lifted, rejected=rejected, before_hold={"box": Lk["objects"]["box"], "step": step},
               final={k: L1[k] for k in ("objects", "box_ends", "check_success", "tilt_deg", "touching", "grippers_open")}, compute_s=round(inv.get("compute_s", 0.0), 2), calls=inv.get("calls"),
               decisions=inv.get("decisions", [])[-4:])
    agent = {"outcome": cat, "end": str(end)[:40], "steps_used": used, "blocks_lifted": int(lifted), "evidence": (inv.get("decisions") or [{}])[-1].get("evidence", "")[:120]}
    return rec, agent


def install():
    SCR.ScenePort, SCR.run_item = ScenePort, run_item


_call = SCR.ScenePort.__call__


def observed(self, **req):
    """Observation only: every label reply the scorer asks for anyway is also written to <label>/labels.jsonl (trusted)."""
    r = _call(self, **req)
    if req.get("op") == "construct":
        self.item = req["item"]["id"]
    elif req.get("op") == "labels":
        with open(self.dir / "labels.jsonl", "a") as f:
            f.write(json.dumps({"id": self.item, **{k: r[k] for k in ("objects", "box_ends", "check_success", "tilt_deg", "touching", "grippers_open", "fingers") if k in r}}) + "\n")
    return r
