"""Effective S3 launch configuration (turn 90). Runs m10_ts3's REAL configure() and REAL _measure() (the real library check,
simulator-busy, footprint and disk checks) through run() or run_attempt2(); only the two driver functions that start containers
(scale001_m4rc_v1_driver._generate and run_process) are replaced by recorders. Everything this process writes goes under
<tmp>; S1's ledger is redirected there too, so a configuration that reverts to S1 can never touch the real S1 ledger.
Run by tests/test_m10_ts3.py with the policy interpreter (m10_ts_s1.configure imports numpy); CPU only, no container.

  python m10_ts3_effective_drive.py <tmp> run|run_attempt2|run_attempt3 [<label>:<k> ...]     prints one JSON line
Attempt 3 (turn 93): nothing above the process boundary is replaced. The REAL S3 launch adapter (m10_ts3_launch.run_process:
label claim, environment, timeout, cleanup, ledger), the shared classifier and the run record run; only Popen (it writes a launch
folder with full evidence, tests/m10_ts3_fixtures.py, and returns the launcher's status), the clock (300 s per planned seed) and docker
removal are substitutes, and the launch folders go under <tmp>. With <label>:<k>, launch <label> records k official episodes, then
an episode interrupted at step 23 by a transport TimeoutError (status 1), so the one recovery launch runs through the same path."""
import hashlib
import json
import os
import sys
from pathlib import Path

TMP, ENTRY = Path(sys.argv[1]), sys.argv[2]
FAILS = {a.split(":")[0]: int(a.split(":")[1]) for a in sys.argv[3:]}
FAIL = sys.argv[3].split(":") if len(sys.argv) > 3 else None
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import m10_ts3 as S3  # noqa: E402
import m10_ts_s1 as TS  # noqa: E402
import scale001_m4r1_driver as DRV  # noqa: E402
import scale001_m4rc_v1_driver as V  # noqa: E402

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
TS.LEDGER = TMP / "s1_ledger.jsonl"
S3.RUNS, S3.WORK, S3.LEDGER = TMP / "runs", TMP / "w", TMP / "w/gpu_ledger_s3.jsonl"
S3.RUN_RECORD = TMP / "w/run.json"
S3.refusal = lambda: None
if ENTRY == "run":
    S3.INSTR = TMP / "instr.json"
elif ENTRY == "run_attempt3":
    S3.RUN_RECORD3, S3.CLAIM3, S3.RESULT3 = TMP / "w/run_attempt3.json", TMP / "w/attempt3.claim", TMP / "w/result3.json"
    S3.refusal_attempt3 = lambda: None
    S3.WORK.mkdir(parents=True)
    (TMP / "runs").mkdir()
    S3.LEDGER.write_text("".join(json.dumps(e) + "\n" for e in TS.jl(S3.ATTEMPT2_LEDGER_FILE)))   # attempts 1 and 2: 1,254.8 s
else:
    S3.RUN_RECORD2 = TMP / "w/run_attempt2.json"
    S3.refusal_attempt2 = lambda: None
    S3.WORK.mkdir(parents=True)
    S3.LEDGER.write_text("".join(json.dumps(e) + "\n" for e in S3.attempt1_ledger()))   # attempt 1's exact ledger seconds
seen = []


def snapshot(kind, label=None, plan=None, timeout_s=None):
    return {"kind": kind, "label": label, "INSTR": str(V.INSTR), "LAUNCHER": str(V.LAUNCHER), "client_ts3": "m10_ts3_client.py" in Path(V.LAUNCHER).read_text(),
            "program": str(V.V3), "program_sha256": sha(V.V3), "plan_programs": sorted({p["capability"] for p in plan or []}),
            "seeds": [p["env_seed"] for p in plan or []], "LEDGER": str(V.LEDGER), "DRV_LEDGER": str(DRV.LEDGER), "CAP_S": V.CAP_S, "DRV_CAP_S": DRV.CAP_S,
            "used_s": DRV.gpu_used_s(), "timeout_s": timeout_s}


def gen(seeds, tag):
    seen.append(snapshot("instructions"))
    DRV.ledger_add(f"rcv1_instructions_{tag}", 700.0, "instructions")
    return {"pairs": {f"{S3.TASK}|{s}": {"instruction": "turn the switch"} for s in seeds}}, 700.0


def run_process(label, plan, timeout_s, kind):
    seen.append(snapshot("launch", label, plan, timeout_s))
    DRV.ledger_add(label, 3000.0, kind)
    rec = S3.RUNS / label / "record"
    rec.mkdir(parents=True)
    n = int(FAIL[1]) if FAIL and FAIL[0] == label else len(plan)
    rows = [{"episode": i, "seed": p["env_seed"], "closed_by": "truncated", "steps": 1200, "success_signal_seen": False, "capability": {"invocations": [], "steps_under_capability": 0}} for i, p in enumerate(plan[:n])]
    if n < len(plan):
        rows.append({"episode": n, "seed": plan[n]["env_seed"], "closed_by": "evaluator exit", "steps": 23, "success_signal_seen": False, "capability": {"invocations": [], "steps_under_capability": 0}})
        (S3.RUNS / label / "eval.log").write_text("Traceback (most recent call last):\n  ...\nTimeoutError: Zenoh query deadline expired for .../step\n")
    (rec / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return 3000.0, 0, {"container_removed": True, "clients_left": []}


V._generate, V.run_process = gen, run_process
if ENTRY == "run_attempt3":
    import subprocess
    import types
    import m10_ts3_fixtures as F
    import m10_ts3_launch as LA
    import scale001_m4_simguard as SG

    clock = F.Clock()                                             # wall and monotonic clocks, advanced together
    INS = S3.instructions()

    class Popen:
        def __init__(self, argv, env, **kw):
            launcher, lab, task, first, n = argv
            plan = json.loads(env["M1B2B_PLAN"])
            cfg = json.loads(env["M3_CFG"])
            run = Path(V.OUT) / lab
            seen.append({**snapshot("launch", lab, plan, self_timeout[0]), "argv": argv[1:], "claimed_before_popen": run.is_dir(),
                         "MANIFEST": env["MANIFEST"], "capability_source": cfg["capability_source"], "priv_dir": cfg["priv_dir"],
                         "deadline_minus_t0": round(float(env["M1B2_DEADLINE"]) - clock.now, 1), "episode_steps": cfg["episode_steps"]})
            k = FAILS.get(lab, len(plan))
            F.launch(run, plan, INS, ["success"] * k + (["interrupted"] + [None] * (len(plan) - k - 1) if k < len(plan) else []), per={i: {"n": 40} for i in range(k)})
            self.returncode, self.pid, self.cost = (1 if k < len(plan) else 0), 4194305, 300.0 * len(plan)   # a pid above the kernel's pid_max: no such process

        def communicate(self, timeout):
            clock.sleep(self.cost)                                # 300 s per planned seed: 3,000 s for a block
            return "", None

    self_timeout = [None]
    _rp = LA.run_process

    def run_process_spy(V_, label, plan, timeout_s, kind, **kw):
        self_timeout[0] = timeout_s
        return _rp(V_, label, plan, timeout_s, kind, **kw)

    V.OUT = str(TMP / "runs")                                    # the label claims and launch folders go under <tmp>
    S3.RUNS = TMP / "runs"
    LA.subprocess = types.SimpleNamespace(Popen=Popen, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired)
    LA.time = clock
    LA.run_process = run_process_spy
    removed = []
    SG.ensure_removed = lambda name, wait_s=60: removed.append(name) or True
log = getattr(S3, ENTRY)()
fin = S3.finish() if ENTRY == "run_attempt3" else None
print(json.dumps({"log": log, "seen": seen, "s1_ledger_written": TS.LEDGER.exists(), "s3_ledger_s": sum(r["wall_s"] for r in TS.jl(S3.LEDGER)),
                  "instr": str(S3.INSTR), "launcher": str(V.LAUNCHER), "ledger": str(S3.LEDGER),
                  "arm_seeds": {a: sorted(json.loads(S3.RESULT3.read_text())[a], key=int) for a in "AB"} if fin else None,
                  "finish": {**{k: fin[k] for k in ("admitted", "not_official", "rejected", "review", "unadmitted_outputs", "execution_complete",
                                                    "execution_incomplete_because", "gpu_unrecorded_upper_bound_s")},
                             "category": fin["decision"]["category"], "valid_pairs": fin["decision"]["valid_pairs"],
                             "verdict_withheld": fin["decision"].get("verdict_withheld")} if fin else None,
                  "run_record": json.loads(S3.RUN_RECORD3.read_text()) if ENTRY == "run_attempt3" else None,
                  "claim": S3.CLAIM3.exists() if ENTRY == "run_attempt3" else None}, default=str))
