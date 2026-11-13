#!/usr/bin/env python3
"""F049 development client (evaluation-only, uncommitted; scratch only, no registered episode, no model calls).

  uv run python f049.py register            write traces/f049/registration.json (hashes, parameters, run plan); refuses to overwrite
  uv run python f049.py dev <tag> <seed>..  downstream49 per seed with the recorded development grasp files -> traces/f049/<tag>/seed_N.json

Refuses any seed outside development seeds 0-79, refuses to overwrite a result (one attempt per scene per tag), and refuses to
run if the worker or a frozen F042-F048 source differs from the registration.
"""
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "traces" / "f049"
WORKER = ROOT / "f049_worker.py"
PY = "/home/jonathan/miniconda3/envs/robocasa/bin/python"
BLOCKED = [3, 4, 5, 8, 10, 11, 13, 22, 27, 33, 36, 39, 44, 51, 54, 58, 65, 77, 78, 79]
F047_48 = ["f047_worker.py", "f047.py", "f047_reg_worker.py", "f047_bringup.py", "f047_eval_worker.py", "f047_eval.py", "f048_worker.py", "f048.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def grasp_dir(s):                                                    # the grasp files the existing development results were computed from
    if s in BLOCKED:
        return "traces/f047/r3_downstream_grasps"
    return "traces/f045/g2" if s < 40 else "traces/f046/b45_grasps" if s < 60 else "traces/f045/eval_v1_f045_grasps"


def one(tag, s):
    out = OUT / tag
    with open(out / f"worker_{s}.log", "w") as log:
        p = subprocess.Popen([PY, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        for req in ({"op": "init", "seed": s}, {"op": "downstream49", "config": {"recorded_grasp_dir": grasp_dir(s)}, "trace_path": str(out / f"trace_{s}.json")}, {"op": "close"}):
            try:
                p.stdin.write(json.dumps(req) + "\n")
                p.stdin.flush()
                line = p.stdout.readline()
            except Exception:
                line = ""
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                r = {"seed": s, "error": x["error"][-3000:], "failed_op": req["op"]}
                break
            if req["op"] == "downstream49":
                r = x["result"]
        try:
            p.stdin.close()
            p.wait(timeout=60)
        except Exception:
            p.kill()
    r["worker_sha256"] = sha(WORKER)
    (out / f"seed_{s}.json").write_text(json.dumps(r, indent=1, default=str))
    if "error" in r:
        return s, "ERROR", r["error"][-300:].replace("\n", " | ")
    a = r.get("auto49") or {}
    return s, r["retreat"]["outcome"], a.get("path"), a.get("outcome"), a.get("extraction_steps"), a.get("rollout_budget"), a.get("wall_s")


if __name__ == "__main__":
    if sys.argv[1] == "register":
        if (OUT / "registration.json").exists():
            sys.exit("registration exists: not overwritten")
        import re
        fr = json.loads((ROOT / "docs" / "f047" / "freeze_v1.json").read_text())
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "registration.json").write_text(json.dumps({
            "experiment": "F049 conditional lattice-search fallback: development verification (scratch, seeds 0-79)",
            "registered_at": subprocess.run(["date", "-Is"], capture_output=True, text=True).stdout.strip(),
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
            "development_set": list(range(80)), "held_out_not_used": "80-179 (and any later block)", "one_attempt_per_scene_per_tag": True,
            "worker_sha256": sha(WORKER), "client_sha256": sha(__file__), "F49_source": re.search(r"^F49 = (\{.*\})$", WORKER.read_text(), re.M).group(1),
            "frozen_sha256": {**fr["frozen_f042_f046_sha256"], **{p: sha(ROOT / p) for p in F047_48}},
            "runs": {"dev": "downstream49 on all 80 development scenes with the recorded development grasp files; the primary pass must reproduce the existing F046 / F047 development results"},
            "reference_results": "traces/f046/final (accessible scenes), traces/f047/r3_downstream (reset-blocked scenes)",
            "diagnosis_note": "the F049 diagnosis ran the frozen pipeline with use_search on development seeds 5, 10, 11, 33, 38, 48, 70, 74, 78 (scratchpad only) before this registration",
            "evidence_kind": "scratch dynamics only; no registered episode"}, indent=1))
        print("registered", OUT / "registration.json")
        sys.exit()
    assert sys.argv[1] == "dev"
    tag, seeds = Path(sys.argv[2]).name, [int(x) for x in sys.argv[3:]]
    bad = [s for s in seeds if not 0 <= s <= 79]
    if bad:
        sys.exit(f"{bad} not in development seeds 0-79: nothing run")
    reg = json.loads((OUT / "registration.json").read_text())
    if sha(WORKER) != reg["worker_sha256"]:
        sys.exit("worker differs from the registration")
    diff = [p for p, h in reg["frozen_sha256"].items() if sha(ROOT / p) != h]
    if diff:
        sys.exit(f"frozen F042-F048 sources changed: {diff}")
    done = [s for s in seeds if (OUT / tag / f"seed_{s}.json").exists()]
    if done:
        sys.exit(f"results exist for {done} under {tag}: one attempt per scene, nothing run")
    (OUT / tag).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(int(os.environ.get("F049_PAR", "20"))) as ex:
        for row in ex.map(lambda s: one(tag, s), seeds):
            print("F049 dev", tag, row, flush=True)
