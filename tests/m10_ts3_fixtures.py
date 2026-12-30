"""S3 attempt-3 launch folders as the recorder stack, the server's privileged recorder and run_ts3r3.sh write them (turn 93).
Field names and row shapes follow the real records (ts_s1, the archived ts2_score3_v3 and ts3r2_A1: summary, reset/guard/
capability events, calling.jsonl initiations and call ends, client step rows 0..N, server rows 0..N with a header and trailer).
Used by tests/test_m10_ts3_remediation.py, tests/m10_ts3_effective_drive.py and the before/after falsification script. CPU only."""
import json
import subprocess
from pathlib import Path

class Clock:
    """Fake clock for the adapter (m10_ts3_launch.time): sleep() advances the wall clock and the monotonic clock together;
    adjust() moves the wall clock only, as an NTP step or a manual change of the system time would."""

    def __init__(self, now=1.8e9):
        self.now, self.mono = now, 5000.0

    def time(self):
        return self.now

    def monotonic(self):
        return self.mono

    def sleep(self, dt):
        self.now += dt
        self.mono += dt

    def adjust(self, dt):
        self.now += dt


HDR = {"kind": "header", "articulations": [{"name": "056_switch", "links": ["base", "link_1", "link_0"]}],
       "robot_active_joints": [f"f{s}_joint{i}" for s in "lr" for i in range(1, 7)] + [f"x{k}" for k in range(26)]}
TB = ("Running rollout 23/1200\rTraceback (most recent call last):\n"
      '  File "/x/lerobot/src/lerobot/scripts/lerobot_eval.py", line 1, in main\n    run()\n'
      '  File "/x/lerobot/src/lerobot/env_server/client.py", line 231, in request\n    reply = self._query(key)\n'
      '  File "/x/lerobot/src/lerobot/transport/zenoh.py", line 466, in query\n    raise TimeoutError(f"Zenoh query deadline expired for {key}")\n'
      "TimeoutError: Zenoh query deadline expired for lerobot/env/v1/x/step\n"
      "\n\n          \x1b[A[W1213 07:24:21.298712170 AllocatorConfig.cpp:28] Warning: PYTORCH_CUDA_ALLOC_CONF is deprecated (function operator())\n")
DONE = {"container_removed": True, "clients_left": []}


def jl(p, rows, mode="a"):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, mode) as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))


def priv_row(step, succ=None, q=0.0, contacts=()):
    return {"step": step, "articulations": {"056_switch": {"qpos": [q], "root": [0.2, 0.1, 0.8, 1, 0, 0, 0]}}, "robot_qpos_measured": {"left": [0.0] * 38},
            "gripper_fingers_measured": {"left": [{"joint": "fl_joint7", "qpos": 0.04}], "right": [{"joint": "fr_joint7", "qpos": 0.04}]},
            "contacts": [list(c) for c in contacts], "is_success": succ}


def start(run):
    jl(Path(run) / "record/events.jsonl", [{"kind": "evaluator_start", "derived": "m10_ts3_client"}])


def episode(run, i, p, instruction, end, n=None, *, calls=(), server_extra=0, server_success_at=None, summary=True, client_rows=None,
            priv="full", trailer=True, row=None, guard_ok=True, src="policy", patch=None):
    """One planned episode i (plan entry p). end: "success" | "failure" | "interrupted". calls: summary invocations; each gets an
    initiation + call end row and capability start/end events (an "open" call: initiation and start only, no summary).
    server_extra: server rows beyond the client's last (an unanswered request). priv: "full" | "none" | "header_only" | "no_header".
    patch: fields overriding the summary (e.g. a short "truncated"). Returns the summary row."""
    run, seed = Path(run), p["env_seed"]
    n = n if n is not None else {"success": 120, "failure": 1200, "interrupted": 23}[end]
    rec, ev = run / "record", run / "record/events.jsonl"
    jl(ev, [{"kind": "guard", "episode": i, "ok": guard_ok, "why": [] if guard_ok else ["host memory floor"]}])
    if not guard_ok:
        return None
    jl(ev, [{"kind": "reset", "episode": i, "seed": seed, "plan": {**p, "evaluator_seed_replaced": [seed]}, "reset_s": 40.0}])
    d = rec / f"ep{i:02d}_seed{seed}"
    rows = [{"step": 0, "state": [0.0] * 14}]
    for k in range(1, n + 1):
        last = k == n
        rows.append({"step": k, "t": 1.0 + k, "source": src, "terminated": end == "success" and last, "truncated": end == "failure" and last,
                     "is_success": end == "success" and last})
    jl(d / "steps.jsonl", rows if client_rows is None else client_rows(rows), mode="w")
    inv = []
    for c in calls:
        jl(rec / "calling.jsonl", [{"episode": i, "seed": seed, "kind": "external_initiation", "step": c["start_step"]}])
        jl(ev, [{"kind": "capability_start", "episode": i, "step": c["start_step"], "ok": True}])
        if c.get("end") == "open":
            continue
        jl(rec / "calling.jsonl", [{"episode": i, "seed": seed, "kind": "call_end", "step": c["end_step"], "end": c["end"]}])
        jl(ev, [{"kind": "capability_end", "episode": i, "step": c["end_step"], "why": c["end"]}])
        inv.append(c)
    if priv != "none":
        m = n + server_extra
        body = [] if priv == "header_only" else [(row or priv_row)(k, None if k == 0 else (k == (server_success_at or (n if end == "success" else -1))))
                                                 for k in range(m + 1)]
        jl(run / f"privileged/priv_turn_switch_seed{seed}_ep{i:02d}.jsonl",
           ([] if priv == "no_header" else [{**HDR, "seed": seed}]) + body + ([{"kind": "trailer", "recorder_errors": 0}] if trailer else []), mode="w")
    s = {"episode": i, "seed": seed, "steps": n, "success_signal_seen": end == "success", "closed_by": {"success": "terminated", "failure": "truncated",
         "interrupted": "evaluator exit"}[end], "instruction": instruction, "plan": {**p, "evaluator_seed_replaced": [seed]}, "first_chunk_sha256": "abc",
         "torch_rng_after_reseed": {"cpu": "x"}, "capability": {"invocations": inv, "steps_under_capability": sum(c.get("steps", 0) for c in inv)},
         "trigger_candidates": [{"acted": True}] * len(inv), **(patch or {})}
    if summary:
        jl(rec / "episodes.jsonl", [s])
    return s


def finish(run, rc=0, log=None, exit_event=True):
    """The evaluator's exit (event), its log and run_ts3r3.sh's eval_exit marker."""
    run = Path(run)
    if exit_event:
        jl(run / "record/events.jsonl", [{"kind": "evaluator_exit"}])
    (run / "eval.log").write_text(log if log is not None else "INFO End of eval\n[W1213 07:24:21.298712170 AllocatorConfig.cpp:28] Warning: x\n")
    (run / "markers.txt").write_text(f"1797175095.222 sampler_start\n1797175462.469 eval_exit={rc}\n1797175463.351 docker_rm_exit=0\n")


def launch(run, plan, instructions, ends, *, rc=None, log=None, exit_event=True, per=None):
    """A whole launch: ends[i] is "success" | "failure" | "interrupted" | None (unstarted, nothing written); per: {i: episode()
    options}. An interrupted episode gets the transport traceback and rc 1 unless given."""
    start(run)
    for i, (p, e) in enumerate(zip(plan, ends)):
        if e is not None:
            episode(run, i, p, instructions[p["env_seed"]], e, **(per or {}).get(i, {}))
    bad = any(e != "success" and e != "failure" for e in ends)
    finish(run, rc if rc is not None else (1 if bad else 0), log if log is not None else (TB if bad else None), exit_event)


def step(S, root, lab, arm, plan, rc=0, cleanup=None, recovery_of=None):
    """A committed run-record step for an existing launch folder, as m10_ts3._launch3 leaves it after classification (turn 94):
    identity, process metadata, return code, cleanup, charge, the shared classifier's result and the evidence hashes."""
    import m10_ts3_outcome as OC
    raw = {"rc": rc, "cleanup": dict(cleanup or DONE)}
    c = OC.classify(Path(root) / lab, plan, S.instructions(), raw)
    return {"step": lab, "arm": arm, "seeds": [p["env_seed"] for p in plan], "recovery_of": recovery_of, "program": str(S.PROGRAM[arm]),
            "program_sha256": S.sha(S.PROGRAM[arm]), "phase": "classified", "timeout_s": 5400, "teardown_reserve_s": 360, "t_intent_wall": 1000.0, "pid": 4242,
            "t_start_wall": 1000.5, "t_end_wall": 1100.5, "wall_s": 100.0, "gpu_used_s": 1354.8, "storage_gb": 0.1, **raw,
            "classification": json.loads(json.dumps({k: v for k, v in c.items() if k != "rerun"}, default=str)), "evidence": OC.evidence(Path(root) / lab)}


def run_record(steps, recoveries=(), end="complete"):
    """The attempt-3 run record with its terminal record (run_attempt3 writes both at its end)."""
    return {"end": end, "attempt": 3, "recoveries": list(recoveries), "steps": steps, "execution_complete": end == "complete",
            "terminal": {"end": end, "t_wall": 2000.0}}


def stub_launcher(tmp_path, launcher, eval_rc=0, exec_rc=0, rm_rc=0):
    """Run a copy of the launcher with its two root paths under tmp and stub docker / nvidia-smi / timeout / sleep on PATH (the
    evaluator is the `timeout` stub: it exits with eval_rc). HOME is tmp, so no credential file is read. Returns (rc, markers)."""
    S, B = tmp_path / "S", tmp_path / "bin"
    (S / "out/m4r1").mkdir(parents=True, exist_ok=True)
    B.mkdir(exist_ok=True)
    stubs = {"docker": f'case "$1" in exec) exit {exec_rc};; rm) exit {rm_rc};; logs) echo server;; esac; exit 0',
             "nvidia-smi": "echo 0", "timeout": f"echo evaluator; exit {eval_rc}", "sleep": "exec /usr/bin/sleep 0.02"}
    for k, v in stubs.items():
        (B / k).write_text(f"#!/bin/bash\n{v}\n")
        (B / k).chmod(0o755)
    text = Path(launcher).read_text()
    roots = "S=/home/user/workspace/robot_policy/external/scale001; R=/home/user/workspace/robot_policy/robot-agent"
    assert text.count(roots) == 1
    sh = tmp_path / "launcher.sh"
    sh.write_text(text.replace(roots, f"S={S}; R={Path(__file__).resolve().parents[1]}"))
    sh.chmod(0o755)
    env = {"PATH": f"{B}:/usr/bin:/bin", "HOME": str(tmp_path), "MANIFEST": "m", "M1B2B_PLAN": "[]", "M3_CFG": "{}"}
    p = subprocess.run([str(sh), "L", "turn_switch", "14100", "10"], env=env, capture_output=True, text=True, timeout=120)
    return p.returncode, (S / "out/m4r1/L/markers.txt").read_text()
