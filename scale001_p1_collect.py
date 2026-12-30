#!/usr/bin/env python3
"""SCALE001-M3-P1 RGB-D observation collection (declared agent-sensor extension; separate from all M0-M3 records).

  python3 scale001_p1_collect.py acquisition [label]       the 12 frozen M3 acquisition cases replayed to their trigger, after an
                                                           integrity episode (first case, recorder OFF) in the same process
  python3 scale001_p1_collect.py diagnostic [parts]       pi0.5 rollouts (arm A), one process, on the declared
                                                           hanging_mug diagnostic scenes of the given partitions
                                                           (default dev_validation,internal_confirmation)
  python3 scale001_p1_collect.py absent <task>             pi0.5 rollouts (arm A) of a mug-free task on the declared
                                                           absent-object scenes (genuine "object not present" condition)
  python3 scale001_p1_collect.py ledger

Everything runs through external/scale001/run_p1.sh (= run_m3.sh + the RGB-D recorder) with the unchanged M3 harness
client; outputs go to out/p1/<label>; never to out/m0..m3. GPU wall time of every process is appended to
out/p1/gpu_wall_ledger.jsonl and a run starts only if the ledger plus its declared worst case fits the 2 GPU-h cap.
NOTE: the `steps` argument sets M3_CFG episode_steps, which the M3 client uses only for a capability's remaining-step
budget; it does NOT shorten arm-A episodes: they end at lerobot's 1200-step limit or on success (found after the
absent-scene runs; the diagnostic run's GPU cap is therefore enforced by an external watchdog, see the P1 results).
No policy, processor or action semantics change; the recorder only reads the pictures RoboTwin already rendered."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent
EXT = Path("/home/user/workspace/robot_policy/external/scale001")
OUT = EXT / "out/p1"
LEDGER = OUT / "gpu_wall_ledger.jsonl"
CAP_S = 2 * 3600
ACQ_CASES = R / "docs/scale001/m3/acq_cases.json"
M3_MANIFEST = R / "docs/scale001/m3/instructions_m3.json"
DIAG = R / "docs/scale001/p1/diagnostic_scenes.json"
PROBE = EXT / "out/m3/probes/abstain.py"
CFG_BASE = {"task": "hanging_mug", "relation": "engaged", "release_index_n": 2, "settle_window": 20, "persist": 5, "max_interventions": 2, "episode_steps": 1200}


def used_s():
    return sum(json.loads(l)["wall_s"] for l in open(LEDGER)) if LEDGER.exists() else 0.0


def _run(label, plan, manifest, worst_s, every, record_eps="", task="hanging_mug", steps=1200):
    o = OUT / label
    if o.exists():
        raise SystemExit(f"{o} exists; labels are never reused")
    if used_s() + worst_s > CAP_S:
        raise SystemExit(f"GPU cap: ledger {used_s() / 3600:.2f} h + worst case {worst_s / 3600:.2f} h > 2 h; not started")
    cfg = {**CFG_BASE, "task": task, "episode_steps": steps, "priv_dir": str(o / "privileged"), "rt_dir": str(o / "rt"), "cap_work_dir": str(o / "cap"), "capability_source": str(PROBE)}
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "MANIFEST": str(manifest), "M1B2B_PLAN": json.dumps(plan), "M3_CFG": json.dumps(cfg),
           "M1B2_INTEGRITY": "0", "P1_EVERY": str(every), "P1_RECORD_EPISODES": record_eps}
    t = time.time()
    p = subprocess.run([str(EXT / "run_p1.sh"), label, task, str(plan[0]["env_seed"]), str(len(plan))], env=env, capture_output=True, text=True, cwd=str(EXT))
    wall = round(time.time() - t, 1)
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"label": label, "episodes": len(plan), "wall_s": wall, "kind": "collection", "t": time.time()}) + "\n")
    eps = [json.loads(l) for l in open(o / "record/episodes.jsonl")] if (o / "record/episodes.jsonl").exists() else []
    print(label, "episodes", len(eps), "of", len(plan), "wall", wall, "ledger h", round(used_s() / 3600, 3), p.stdout[-300:], flush=True)
    return o, eps


def _replay_plan(cs):
    return [{"env_seed": c["env_seed"], "policy_seed": c["policy_seed"], "arm": "E", "rollout": c["case"], "capability": str(PROBE),
             "replay": {"steps": c["steps"], "until": c["trigger_step"]}, "stop_after_capability": 0} for c in cs]


def acquisition(label="acquisition"):
    """The 12 frozen M3 acquisition cases replayed to their trigger, preceded by an INTEGRITY episode: the first case
    replayed once more with the recorder OFF (episode 0, nothing written); episode 1 is the same case with it ON, so
    the simulator records of episodes 0 and 1 must be identical if the recorder does not perturb anything."""
    cs = json.load(open(ACQ_CASES))["cases"]
    plan = _replay_plan([cs[0]] + cs)
    plan[0]["rollout"] += "_recorder_off"
    _run(label, plan, M3_MANIFEST, 2100, 10, record_eps=",".join(str(i) for i in range(1, len(plan))))


def _scenes(task, parts):
    d = json.load(open(DIAG))["partitions"]
    return [int(sc.split("|")[1]) for p in parts for sc in d[p] if sc.split("|")[0] == task]


def _policy_seed(task, s):
    return int(hashlib.sha256(f"scale001-p1|policy|{task}|{s}".encode()).hexdigest()[:8], 16)


def diagnostic(parts="dev_validation,internal_confirmation"):
    ps = parts.split(",")
    plan = [{"env_seed": s, "policy_seed": _policy_seed("hanging_mug", s), "arm": "A", "rollout": f"diag_{s}"} for s in _scenes("hanging_mug", ps)]
    _run("diag", plan, R / "docs/scale001/p1/instructions_diag.json", 180 * len(plan) + 400, 20, steps=600)


def absent(task):
    plan = [{"env_seed": s, "policy_seed": _policy_seed(task, s), "arm": "A", "rollout": f"absent_{task}_{s}"} for s in _scenes(task, ("acquisition", "dev_validation", "internal_confirmation"))]
    _run(f"absent_{task}", plan, R / "docs/scale001/p1/instructions_absent.json", 150 * len(plan) + 400, 20, task=task, steps=400)

if __name__ == "__main__":
    cmd, *a = sys.argv[1:] or [""]
    if cmd == "ledger":
        print(round(used_s() / 3600, 3), "GPU-h of 2")
    else:
        {"acquisition": acquisition, "diagnostic": diagnostic, "absent": absent}[cmd](*a)
