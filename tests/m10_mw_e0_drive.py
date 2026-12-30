"""Effective E0 configuration and run-once execution path (turn 99). Runs m10_mw_e0's REAL run() and finish(): the real
configure(), library check, simulator-busy, footprint and disk checks, the REAL S3 launch adapter (label claim, environment,
timeout, cleanup, ledger), the shared classifier and the run record. Substitutes only: the generator (records the effective
configuration, charges the ledger), Popen (writes a launch folder with full evidence, tests/m10_mw_e0_fixtures.py), the clock and
docker removal. Everything written goes under <tmp>. Policy interpreter (the driver imports numpy); CPU only, no container.

  python m10_mw_e0_drive.py <tmp> ok | genfail | fail0 | fail3 | retryfail | slow | deadline      prints one JSON line"""
import json
import subprocess
import sys
import types
from pathlib import Path

TMP, CASE = Path(sys.argv[1]), sys.argv[2]
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import m10_mw_e0 as E  # noqa: E402
import m10_mw_e0_fixtures as MF  # noqa: E402
import m10_ts3_fixtures as F  # noqa: E402
import m10_ts3_launch as LA  # noqa: E402
import m10_ts_s1 as TS  # noqa: E402
import scale001_m4_simguard as SG  # noqa: E402
import scale001_m4r1_driver as DRV  # noqa: E402
import scale001_m4rc_v1_driver as V  # noqa: E402

E.RUNS, E.WORK = TMP / "runs", TMP / "w"
E.LEDGER, E.RUN_RECORD, E.CLAIM = E.WORK / "gpu_ledger_e0.jsonl", E.WORK / "run_e0.json", E.WORK / "e0.claim"
E.INSTR, E.RESULT, E.AUTH = TMP / "docs/instructions_mw_e0.json", TMP / "docs/e0_result.json", TMP / "docs/e0_authorization.json"
(TMP / "docs").mkdir()
E.RUNS.mkdir()
E.refusal = lambda: None
s1_ledger, s1_task = Path(TS.LEDGER).read_bytes() if Path(TS.LEDGER).exists() else None, TS.TASK
seen, removed, clock = [], [], F.Clock()
FULL = 150.0 * 20
PLAN_ENDS = (["success", "failure", "failure"] * 7)[:20]            # 7 successes, 13 failures; failure kinds cycle (fixtures)


def gen(seeds, tag):
    seen.append({"kind": "instructions", "tag": tag, "task_global": V.TASK, **E.effective(V)})
    DRV.ledger_add(f"rcv1_instructions_{tag}", 350.0, "instructions")
    clock.sleep(350.0)
    (E.RUNS / f"rcv1_instructions_{tag}").mkdir()
    if CASE == "genfail":
        sys.exit("generator failed rc=1: stub")
    return {"pairs": {f"{V.TASK}|{s}": {"instruction": "Use the left arm to open the microwave."} for s in seeds}}, 350.0


class Popen:
    def __init__(self, argv, env, **kw):
        launcher, lab, task, first, n = argv
        plan, cfg = json.loads(env["M1B2B_PLAN"]), json.loads(env["M3_CFG"])
        run = Path(V.OUT) / lab
        seen.append({"kind": "launch", "label": lab, "argv_task": task, "argv_first_seed": first, "argv_n": n, "claimed_before_popen": run.is_dir(),
                     "MANIFEST": env["MANIFEST"], "cfg_task": cfg["task"], "cfg_episode_steps": cfg["episode_steps"], "capability_source": cfg["capability_source"],
                     "priv_dir": cfg["priv_dir"], "plan_keys": sorted({k for p in plan for k in p}), "seeds": [p["env_seed"] for p in plan],
                     "deadline_minus_t0": round(float(env["M1B2_DEADLINE"]) - clock.now, 1), "timeout_s": timeout[0], "used_s_before": DRV.gpu_used_s(),
                     "no_anthropic_env": not any(k.startswith("ANTHROPIC") for k in env), **E.effective(V)})
        ins = E.instructions()
        first_launch = lab == E.LABEL
        k = {"fail0": 0, "retryfail": 0, "slow": 0, "fail3": 3}.get(CASE, len(plan)) if first_launch or CASE == "retryfail" else len(plan)
        if CASE == "deadline":                                    # the recorder's deadline guard refuses episode 18: a stop with 18 officials
            ends = PLAN_ENDS[:18] + [None, None]
        else:
            ends = PLAN_ENDS[:k] + (["interrupted"] + [None] * (len(plan) - k - 1) if k < len(plan) else [])
        with E.task_records():
            MF.launch(run, plan, ins, ends)
        if CASE == "deadline":
            F.jl(run / "record/events.jsonl", [{"kind": "guard", "episode": 18, "ok": False, "why": ["deadline"]}])
            ev = [json.loads(x) for x in (run / "record/events.jsonl").read_text().splitlines()]
            ev = [e for e in ev if e.get("kind") != "evaluator_exit"] + [{"kind": "evaluator_exit"}]
            (run / "record/events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
        failed = k < len(plan) and CASE != "deadline"
        self.cost = 4000.0 if CASE == "slow" and first_launch else (300.0 + 150.0 * k if failed else FULL)
        self.returncode, self.pid = (1 if failed else 0), 4194305   # a pid above pid_max: no such process

    def communicate(self, timeout):
        if self.cost > timeout:                                   # the adapter's watchdog
            clock.sleep(timeout)
            raise subprocess.TimeoutExpired("launcher", timeout)
        clock.sleep(self.cost)
        return "", None

    def wait(self, timeout=None):
        return 0


timeout = [None]
_rp = LA.run_process


def spy(V_, label, plan, timeout_s, kind, **kw):
    timeout[0] = timeout_s
    return _rp(V_, label, plan, timeout_s, kind, **kw)


V._generate = gen
V.OUT = str(E.RUNS)
LA.subprocess = types.SimpleNamespace(Popen=Popen, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired)
LA.time, E.time, LA.run_process = clock, clock, spy
SG.ensure_removed = lambda name, wait_s=60: removed.append(name) or True
log = E.run()
again = None
try:
    E.refusal = lambda: None
    E.run()
except SystemExit as e:
    again = str(e)
fin = E.finish()
led = TS.jl(E.LEDGER)
print(json.dumps({"log": log, "seen": seen, "removed": removed, "second_run": again, "ledger": [(x["label"], x["wall_s"]) for x in led],
                  "record_problem": fin["record_problem"], "gates": fin["gates"], "episodes": fin["episodes"], "resources": fin["resources"],
                  "written": sorted(str(p.relative_to(TMP)) for p in TMP.rglob("*") if p.is_file() and "runs/mw_e0" not in str(p)),
                  "s1_ledger_untouched": (Path(TS.LEDGER).read_bytes() if Path(TS.LEDGER).exists() else None) == s1_ledger, "ts_task_restored": TS.TASK == s1_task,
                  "run_record": json.loads(E.RUN_RECORD.read_text()), "claim": E.CLAIM.exists()}, default=str))
