#!/usr/bin/env python3
"""F047 registered-environment bring-up client (evaluation-only, uncommitted). Retreat only; no extraction.

  uv run python f047_bringup.py register        write traces/f047/bringup_registration.json (cases, hashes); refuses to overwrite
  uv run python f047_bringup.py interface 36    no-motion interface verification -> traces/f047/bringup/interface_36.json
  uv run python f047_bringup.py run             ONE registered retreat per registered case -> traces/f047/bringup/seed_N.json

`run` refuses unless the registration matches the current files and carries "approved": true, and refuses to overwrite a result.
"""
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "traces" / "f047"
REGF = OUT / "bringup_registration.json"
WORKER = ROOT / "f047_reg_worker.py"
PY = "/home/jonathan/miniconda3/envs/robocasa/bin/python"
CASES = [36, 54, 22, 51]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def call(op, s, cfg, tag):
    d = OUT / "bringup"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"worker_{tag}_{s}.log", "w") as log:
        p = subprocess.Popen([PY, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**__import__("os").environ, "MUJOCO_GL": "egl"})
        r = None
        for req in ({"op": "init", "seed": s}, {"op": op, "config": cfg, "trace_path": str(d / f"trace_{tag}_{s}.json")}, {"op": "close"}):
            p.stdin.write(json.dumps(req) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                r = {"seed": s, "error": x["error"][-3000:], "failed_op": req["op"]}
                break
            if req["op"] == op:
                r = x["result"]
        try:
            p.stdin.close()
            p.wait(timeout=60)
        except Exception:
            p.kill()
    r["worker_sha256"] = {"f047_reg_worker.py": sha(WORKER), "f047_worker.py": sha(ROOT / "f047_worker.py")}
    return r


if __name__ == "__main__":
    cmd = sys.argv[1]
    v2 = json.loads((OUT / "registration.json").read_text())
    if cmd == "register":
        if REGF.exists():
            sys.exit("bring-up registration exists: not overwritten")
        REGF.write_text(json.dumps({
            "experiment": "F047 limited registered-environment bring-up: retreat only, development seeds",
            "registered_at": subprocess.run(["date", "-Is"], capture_output=True, text=True).stdout.strip(),
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
            "cases": CASES, "one_attempt_no_retry": True, "no_extraction": True, "held_out_not_used": "80-99",
            "candidate": "f047_worker.py as frozen in traces/f047/registration.json (revision 2), unchanged",
            "sha256": {"f047_worker.py": sha(ROOT / "f047_worker.py"), "f047_reg_worker.py": sha(WORKER), "f047_bringup.py": sha(__file__)},
            "frozen_sha256": v2["frozen_sha256"], "scratch_predictions": "traces/f047/r2_nominal/seed_N.json",
            "handover_hold_steps": 10, "approved": True,
            "approval": "user review decision: 'approve a limited registered-environment bring-up on development seeds only' (seeds 36, 54, 22, 51; retreat only)"}, indent=1))
        print("registered", REGF)
        sys.exit()
    SREG, SCFG = OUT / "stoptest_registration.json", {"retreat": {"inject_stop_at_step": 15}}
    if cmd == "stop_register":
        if SREG.exists():
            sys.exit("stop-test registration exists: not overwritten")
        SREG.write_text(json.dumps({
            "experiment": "F047 registered-environment protective-stop test: retreat only, forced stop at step 15 (cruise speed)",
            "registered_at": subprocess.run(["date", "-Is"], capture_output=True, text=True).stdout.strip(), "case": 54, "config": SCFG, "one_attempt_no_retry": True, "no_extraction": True,
            "candidate": "f047_worker.py as frozen in traces/f047/registration.json (revision 2), unchanged",
            "sha256": {"f047_worker.py": sha(ROOT / "f047_worker.py"), "f047_reg_worker.py": sha(WORKER)}, "frozen_sha256": v2["frozen_sha256"],
            "measurement_worker_note": "f047_reg_worker.py differs from the bring-up registration only by extra substep measurements (speed, base joint position, finger position, yaw) and the stopped-state record",
            "scratch_reference": "traces/f047/r2_stop15/seed_54.json", "approved": True,
            "approval": "user review decision: 'approve one additional registered-environment protective-stop test' (development seed 54, one attempt)"}, indent=1))
        print("registered", SREG)
        sys.exit()
    if cmd in ("stop_stub", "stop_run"):
        sreg = json.loads(SREG.read_text())
        bad = [p for p, h in {**sreg["sha256"], **sreg["frozen_sha256"]}.items() if sha(ROOT / p) != h]
        if bad or sha(ROOT / "f047_worker.py") != v2["worker_sha256"]:
            sys.exit(f"files differ from the stop-test registration: {bad}")
        if cmd == "stop_stub":                                         # no physics: exercises the code path only
            r = call("stubtest", 54, SCFG, "stopstub")
            print("stub", r.get("outcome"), r.get("stop_reason"), r.get("steps"), r.get("env_timestep"), r.get("qpos_sha_unchanged"), r.get("error", "")[-800:])
            sys.exit()
        dst = OUT / "bringup" / "stoptest_seed_54.json"
        if dst.exists() or not sreg.get("approved"):
            sys.exit("stop test already run (one attempt) or not approved: nothing run")
        r = call("bringup", 54, SCFG, "stoptest")
        dst.write_text(json.dumps(r, indent=1, default=str))
        rr = r.get("retreat", r)
        print("F047 stop test", 54, rr.get("outcome", "ERROR"), rr.get("stop_reason"), rr.get("steps"), r.get("after_stop"), r.get("error", "")[-500:])
        sys.exit()
    reg = json.loads(REGF.read_text())
    bad = [p for p, h in {**reg["sha256"], **reg["frozen_sha256"]}.items() if p != "f047_bringup.py" and sha(ROOT / p) != h]
    if bad or sha(ROOT / "f047_worker.py") != v2["worker_sha256"]:
        sys.exit(f"files differ from the registration: {bad}")
    if cmd == "interface":
        s = int(sys.argv[2])
        (OUT / "bringup").mkdir(parents=True, exist_ok=True)
        (OUT / "bringup" / f"interface_{s}.json").write_text(json.dumps(call("interface", s, {}, "interface"), indent=1, default=str))
        print("interface", s, "written")
    elif cmd == "run":
        if not reg.get("approved"):
            sys.exit("not approved")
        done = [s for s in reg["cases"] if (OUT / "bringup" / f"seed_{s}.json").exists()]
        if done:
            sys.exit(f"results exist for {done}: one attempt per case, nothing run")

        def one(s):
            r = call("bringup", s, {}, "bringup")
            (OUT / "bringup" / f"seed_{s}.json").write_text(json.dumps(r, indent=1, default=str))
            rr = r.get("retreat", r)
            return s, rr.get("outcome", "ERROR"), rr.get("stop_reason"), rr.get("steps"), (r.get("handover") or {}).get("monitor_stop"), r.get("error", "")[-300:]
        with ThreadPoolExecutor(4) as ex:
            for row in ex.map(one, reg["cases"]):
                print("F047 bringup", row, flush=True)
    elif cmd in ("stop_register", "stop_stub", "stop_run"):            # one forced protective stop on development seed 54 (separately approved)
        pass
    else:
        sys.exit(f"unknown command {cmd}")
