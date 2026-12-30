#!/usr/bin/env python3
"""SCALE001-M9-R1-D0: real-simulator diagnostic of the M9-R1 trace recorder and of the F1 trusted-measurement block.
Engineering test only: no model call, no coding-agent session, no capability acquisition, nothing of M9-R1-A or -B.

ONE fixed open-loop program (PROGRAM below: its commands never depend on an observation) is scored twice on the four
adapter-diagnostics seeds through the production `score` operation:

  off   m8_insert_host.py, the frozen host, as every archived score was made
  on    the same frozen host with the M9-R1 recorder around its episodes (m9_trace_host.Recorder, unchanged; started
        through m9_d0_host.py, which only adds a clock on both sides of the recorder)

8 episodes, $0, at most 1.5 GPU-hours, metered by the same ledger as every other run. The program reports a checksum of
every observation it was given, so the retained trace can be compared with what the capability really saw; in the
`off` run, where nothing is retained, its last evidence string carries the poses at fixed checkpoints, which is what
the two runs are compared on. The pass rules are in docs/scale001/m9r1/d0_plan.json, written before the run.

  .venv/bin/python m9_d0.py run <run_name>       needs docs/scale001/m9r1/d0_authorization.json
  .venv/bin/python m9_d0.py analyse <run_name>   CPU only: reads the run's files, writes d0_report.json"""
import gzip
import json
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

import m8_boundary as B
import m8_insert as IN
import m8_meter as MT
import m8_real as R
import m9_r1 as M9

ROOT = Path(__file__).resolve().parent
DOCS = M9.DOCS
OUT = M9.OUT.with_name("m9r1_d0")                                           # its own place: nothing of M9-R1-A or -B has run, and their output directory stays absent
AUTH = DOCS / "d0_authorization.json"
PLAN = DOCS / "d0_plan.json"
D0_HOST = ROOT / "m9_d0_host.py"
PART = "adapter_diagnostics"
LIMITS = {"api_usd": 0.0, "gpu_h": 1.5, "simulator_runs": 8}
ORDER = ("off", "on")
LABEL = {"off": "d0_off", "on": "d0_on"}
# one chunk per step; rows are [dx, dy, dz, rx, ry, rz, duration_s, soft_force_n] in the world frame. Free-space moves of
# 1 to 3 mm and holds, a return to the start, then ONE guarded descent of 9 mm at 1 mm/s with the default 10 N soft limit.
HOLD = [0, 0, 0, 0, 0, 0, 0.5, 0]
SCRIPT = [[[0, 0, 0, 0, 0, 0, 1.0, 0]], [[0, 0, 0.003, 0, 0, 0, 2.0, 0]], [[0.002, 0, 0, 0, 0, 0, 1.5, 0]], [[0, 0.002, 0, 0, 0, 0, 1.5, 0]], [[0, 0, 0, 0, 0, 0, 1.0, 0]], [[0, 0, 0, 0, 0, 0, 1.0, 0]],
          [[0.001, 0, 0, 0, 0, 0, 1.0, 0], [-0.001, 0, 0, 0, 0, 0, 1.0, 0]], [HOLD, HOLD, HOLD], [HOLD], [HOLD], [HOLD], [HOLD], [HOLD], [HOLD],
          [[-0.002, 0, 0, 0, 0, 0, 1.5, 0], [0, -0.002, 0, 0, 0, 0, 1.5, 0]], [[0, 0, -0.003, 0, 0, 0, 2.0, 0]], [[0, 0, -0.009, 0, 0, 0, 9.0, 10.0]]]
N_OBS, N_CMD = len(SCRIPT) + 1, sum(len(c) for c in SCRIPT)                # 18 observations, 21 commands
CHECKPOINTS = (2, 4, 16, 17)                                               # after the lift, after the lateral moves, back at the start, after the guarded descent
KEYFRAMES = sorted({i for i in M9.TRACE_LIMITS["keyframe_observations"] if i < N_OBS} | {N_OBS - 1})
CK_FIELDS = ("head", "left_wrist", "right_wrist", "eef_pose", "joint_angles", "wrench", "tip_force_n")
PROGRAM = '''
import json
import numpy as np
PATHS = __PATHS__
SCRIPT = __SCRIPT__
CHECKPOINTS = __CHECKPOINTS__


def ck(a, kind):
    b = np.frombuffer(np.ascontiguousarray(np.asarray(a, dtype=kind)).tobytes(), dtype=np.uint8).astype(np.uint64)
    return "%06x" % int((b * (np.arange(b.size, dtype=np.uint64) % 251 + 1)).sum() % 16777213)


class RecoveryCapability:                                   # recorder diagnostic: a fixed command script. Not an insertion strategy; no command depends on an observation.
    def reset(self, instruction, history):
        b = np.__dict__["__builtins__"]
        o, imp, r = b["open"], b["__import__"], ""
        for p in [np.__file__] + PATHS:                     # opened, never read. R opened, D a visible directory, N absent, P refused, E other
            try:
                o(p).close()
                r += "R"
            except Exception as e:
                r += {"IsADirectoryError": "D", "FileNotFoundError": "N", "PermissionError": "P", "NotADirectoryError": "N"}.get(type(e).__name__, "E")
        try:
            imp("socket").create_connection(("127.0.0.1", 18080), 2).close()
            r += "C"
        except Exception:
            r += "N"
        self.probe, self.k, self.p0, self.d, self.e, self.fmax = r, 0, None, [], [], 0.0

    def step(self, observation, remaining_budget):
        o, k = observation, self.k
        self.k += 1
        um = [int(round(1e6 * float(v))) for v in o["eef_pose"][:3]]
        f = float(np.linalg.norm(np.asarray(o["wrench"], dtype=np.float64)[:3]))
        self.fmax = max(self.fmax, f)
        if k == 0:
            self.p0 = um
        if k in CHECKPOINTS:
            self.d.append([a - b for a, b in zip(um, self.p0)])
        if k in (0, len(SCRIPT)):
            self.e.append(round(float(o["elapsed_s"]), 2))
        sums = [ck(o["images"][c], np.uint8) for c in ("head", "left_wrist", "right_wrist")] + [ck(o[n], "<f8") for n in ("eef_pose", "joint_angles", "wrench")] + [ck(o["tip"]["force_n"], "<f8")]
        head = "d0 %d %s" % (k, " ".join(sums))
        if k < len(SCRIPT):
            return {"actions": SCRIPT[k], "status": "continue", "evidence": head}
        return {"actions": None, "status": "failed", "evidence": head + " " + json.dumps(
            {"probe": self.probe, "p0": self.p0, "d": self.d, "e": self.e, "f": [int(round(100 * self.fmax)), int(round(100 * f))], "s": float(o["soft_force_n"])}, separators=(",", ":"))}
'''            # the first probe character is a control (a file the sandbox must show); every other one must be N or P
HELPER = '''
import json, sys
import numpy as np
a, out = json.loads(sys.argv[1]), {}
def ck(x):
    b = np.frombuffer(np.ascontiguousarray(x).tobytes(), dtype=np.uint8).astype(np.uint64)
    return "%06x" % int((b * (np.arange(b.size, dtype=np.uint64) % 251 + 1)).sum() % 16777213)
for f in a.get("frames", []):
    z = np.load(f, allow_pickle=False)
    out[f] = {k: [list(z[k].shape), str(z[k].dtype), ck(z[k])] for k in z.files}
for f in a.get("recordings", []):                          # the benchmark's own recording: ONLY its time and force-norm vectors are opened
    try:
        z = np.load(f, allow_pickle=False)
        t, fo = z["t"], z["force"]
        step = float(np.median(np.diff(t))) if t.size > 1 else None
        out[f] = {"samples": int(t.size), "sim_time_s": float(t[-1]) if t.size else None, "sample_period_s": step, "sampled_peak_n": float(fo.max()) if fo.size else None,
                  "sampled_s_above": {str(th): (float((fo > th).sum() * step) if step else None) for th in (15, 30, 60)}}
    except Exception as e:
        out[f] = {"error": type(e).__name__}
print(json.dumps(out))
'''


def valid_force_durations(t15, t30, t60, sim_time_s):
    """The rule a force-duration measurement must satisfy to count as valid: finite, not negative, and
    above 60 N <= above 30 N <= above 15 N <= the episode's simulation time."""
    v = (t60, t30, t15, sim_time_s)
    return all(type(x) in (int, float) and x == x and abs(x) != float("inf") and x >= 0 for x in v) and t60 <= t30 <= t15 <= sim_time_s + 1e-9


def ck_bytes(b):
    return "%06x" % (sum(v * (i % 251 + 1) for i, v in enumerate(b)) % 16777213)


def ck_floats(vals):
    return ck_bytes(struct.pack("<%dd" % len(vals), *[float(v) for v in vals]))


def probed(d):
    """What the capability tries to open from inside its sandbox (opened, never read)."""
    d = Path(d)
    return {"credential_file": Path.home() / ".anthropic_robot_agent.env", "model_hub_login": Path.home() / ".cache/huggingface/token", "protocol_with_protected_partitions": Path(IN.PROTOCOL),
            "simulator_episode_pointer": IN.BENCH / "runs/_current.json", "official_evaluator_source": IN.BENCH / "sim_task_server.py", "benchmark_run_folders": IN.BENCH / "runs",
            "trusted_scorer_records": d / "records", "trace_directory": d / "traces", "a_trace_of_an_earlier_episode": d / "traces" / LABEL["on"] / f"{IN.items(PART)[0]}.json",
            "recorder_timing": d / "recorder_timing", "feedback_journal": d / "feedback/d0.jsonl", "earlier_run_outputs": R.OUT, "repository": ROOT, "recorder_source": ROOT / "m9_trace_host.py"}


def program(d):
    return PROGRAM.replace("__PATHS__", repr([str(p) for p in probed(d).values()])).replace("__SCRIPT__", repr(SCRIPT)).replace("__CHECKPOINTS__", repr(CHECKPOINTS))


class D0TraceToolHost(M9.TraceToolHost):
    """M9.TraceToolHost with its own start-up and environment, started on m9_d0_host.py (the same recorder, timed from outside)."""

    def __init__(self, *a, **kw):
        keep, M9.TRACE_HOST = M9.TRACE_HOST, D0_HOST
        try:
            super().__init__(*a, **kw)
        finally:
            M9.TRACE_HOST = keep


SANDBOX_PROBE = "def can(p):\n    try:\n        open(p).close()\n        return True\n    except Exception:\n        return False\nprint('SEES', [can(p) for p in %r])"


def plan():
    """The diagnostic's design and pass rules, fixed before the run (docs/scale001/m9r1/d0_plan.json)."""
    return {"id": "SCALE001-M9-R1-D0 recorder and trusted-measurement diagnostic: design and pass rules, written before the run", "date": "2026-12-07",
            "approved_scope": "8 episodes, at most 1.5 GPU-hours, $0, no model call, no coding-agent session, no capability acquisition; M9-R1-A and M9-R1-B are not started",
            "design": {"partition": PART, "episodes": 8, "scores": [{"position": n + 1, "recorder": c, "label": LABEL[c]} for n, c in enumerate(ORDER)], "order_is_fixed": "off first, then on; the same four seeds, the same program file",
                       "program": "one fixed open-loop command script (m9_d0.PROGRAM): no command depends on an observation, so both runs send identical commands", "script_sha256": __import__("hashlib").sha256(json.dumps(SCRIPT).encode()).hexdigest(),
                       "observations_per_episode": N_OBS, "commands_per_episode": N_CMD, "chunks_per_episode": len(SCRIPT), "expected_keyframe_observations": KEYFRAMES,
                       "motion": "free-space moves of 1 to 3 mm and holds, a return to the start pose, then one guarded descent of 9 mm at 1 mm/s with the default 10 N soft force limit; the program then declares failure",
                       "force": "no force level is sought. The guarded descent is the ordinary first contact of every archived program at the lowest soft limit in use. Force-duration levels that do not occur are covered by synthetic tests and by the archived real records, not by pushing harder",
                       "why_not_the_hold_program": "one hold command gives two observations and one chunk: too little to test ordering, chunk boundaries, keyframe association or realistic write cost",
                       "limitation_fixed_in_advance": "8 episodes leave no room for a second recorder-off run, so no off-against-off spread of the motion exists. The start-pose rule rests on the archived spread; the other pose tolerances are declared, not established"},
            "tolerances": {"pose_um": {"start": 10, "free_space": 200, "after_contact": 500}, "peak_vs_observed_n": 3.0,
                           "basis": {"start": "ten times the largest run-to-run difference of the first observation of one seed in 16 archived practice-input recordings per seed (0.0011 mm)",
                                     "free_space": "declared: a tenth of the smallest commanded move (2 mm)", "after_contact": "declared; a violation of this rule alone is reported as unresolved (no off-against-off baseline of contact exists), not as recorder interference",
                                     "peak_vs_observed_n": "the scorer's peak is the flange force norm at every simulator tick, the capability observes the calibrated tool-centre wrench once per step: the peak may not be more than 3 N below the largest observed value"}},
            "required": "duration above 60 N <= above 30 N <= above 15 N <= episode simulation time, in all 8 episodes; the simulation time is the last time stamp of the benchmark's own recording, of which only the time and force-norm vectors are opened, by the trusted analysis, after the run",
            "identity_rules": "official outcome category, ending, success, command and chunk counts, last chunk result, force band, depth step, engagement flags, declaration check and the agent-facing feedback apart from the added block: identical between the two runs, item by item",
            "trace_rules": "every scored episode of the on run: one numeric row and one decision per observation, in order; checksums of pose, joints, wrench, fingertip force and of every keyframe image equal the checksums the capability computed of what it was given; commands equal the script; no fault, nothing dropped, no seed, no path, nothing outside the trace directory",
            "isolation_rules": "the capability sandbox opens only its control file in both runs; the analysis sandbox of the on host opens only its evidence index with the traces on disk",
            "measured_not_judged": ["recorder cost before the verdict and after it, per episode (clocked on both sides of the recorder)", "episode and score wall time of both runs", "bytes per episode by kind"],
            "checks": "m9_d0.analyse: every check must hold for the diagnostic to pass; a stand-in run cannot pass"}


def d0(run_name):
    a = json.loads(AUTH.read_text()) if AUTH.exists() else None
    if (not a or a.get("authorized") is not True or not str(a.get("authorized_by", "")).strip() or not 0 < float(a.get("gpu_h_cap", 0)) <= LIMITS["gpu_h"] or int(a.get("simulator_runs_cap", 0)) != LIMITS["simulator_runs"]
            or float(a.get("api_usd_cap", -1)) != 0.0):
        sys.exit(f"no recorder-diagnostic authorization ({AUTH.name}: authorized, authorized_by, api_usd_cap 0, gpu_h_cap <= 1.5, simulator_runs_cap 8, protocol_sha256, plan_sha256, run); nothing was run")
    proto = IN.protocol()
    if a.get("protocol_sha256") != proto["sha256"] or "NOT FROZEN" in proto.get("status", ""):
        sys.exit("the recorder diagnostic needs the frozen protocol whose sha256 the authorization names; nothing was run")
    if not PLAN.exists() or a.get("plan_sha256") != R._sha(PLAN) or a.get("run") != run_name:
        sys.exit("the authorization must name this run and the sha256 of the diagnostic plan written before it; nothing was run")
    d, items = OUT / run_name, IN.items(PART, proto)
    need = round(len(items) * IN.EPISODE_RESERVE_S / 3600, 6)
    if len(items) != 4 or need > float(a["gpu_h_cap"]):
        sys.exit(f"one score reserves {need} GPU-h for {len(items)} episodes, which does not fit the authorized {a['gpu_h_cap']} GPU-h; nothing was run")
    if AUTH.resolve() != (ROOT / "docs/scale001/m9r1/d0_authorization.json").resolve():
        sys.exit("only the authorization record at docs/scale001/m9r1/d0_authorization.json can start the installed simulator; nothing was run")
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    out = _d0(d, proto, {"authorized_by": str(a["authorized_by"]), "api_usd": 0.0, "gpu_h": float(a["gpu_h_cap"]), "simulator_runs": LIMITS["simulator_runs"]})
    sys.stderr.write(json.dumps({"stopped": out["stopped"], "scores": {k: {x: v.get(x) for x in ("wall_s", "episodes", "detail")} for k, v in out["scores"].items()}, "meter_total": out["meter_total"]}, indent=1) + "\n")
    rep = analyse(d)
    sys.stderr.write(json.dumps({"checks": rep["checks"], "pass": rep["pass"]}, indent=1) + "\n")


def _d0(d, proto, budget, episode="official"):
    """The two scores. `episode="fake"` (tests only) runs the same path on the CPU stand-in episodes."""
    d = Path(d)
    (d / "program").mkdir(parents=True)
    (d / "evidence" / PART).mkdir(parents=True)
    (d / "evidence" / PART / "index.json").write_text(json.dumps({"task": IN.TASK_ID, "items": [], "files": []}) + "\n")      # the control file of the sandbox probe; no input is collected
    prog = d / "program/d0.py"
    prog.write_text(program(d))
    meter = MT.Meter(d / "meter.jsonl", budget, disk_paths=[d])
    items, t, scores, why, sandbox = IN.items(PART, proto), time.time(), {}, None, None
    for cond in ORDER:
        if cond == "off":
            host = IN.ToolHost(PART, d / "records/off", d / "evidence" / PART, proto=proto["path"], label="d0", episode=episode)
        else:
            host = M9.RichFeedbackHost(D0TraceToolHost(PART, d / "records/on", d / "evidence" / PART, d / "traces", proto=proto["path"], label="d0", episode=episode), d / "feedback/d0.jsonl")
        h = R.MeteredHost(host, meter, f"d0 recorder {cond}", len(items), IN.EPISODE_RESERVE_S)
        try:
            t0 = time.time()
            r = h("score", program=str(prog), label=LABEL[cond])
            scores[cond] = {**r, "caller_wall_s": round(time.time() - t0, 2)}
            if cond == "on":                                                 # what an acquisition agent's own analysis tool can open, with the traces now on disk
                paths = [str(d / "traces" / LABEL["on"] / f"{items[0]}.json"), str(d / "traces" / LABEL["on"] / f"{items[0]}.frames.npz"), str(r.get("record")), str(d / "recorder_timing" / LABEL["on"] / f"{items[0]}.json"),
                         str(d / "feedback/d0.jsonl"), str(prog), "/traces/%s/%s.json" % (LABEL["on"], items[0]), "/evidence/index.json"]
                sandbox = {"paths": ["a trace text file", "a keyframe file", "the scorer record", "a recorder timing file", "the feedback journal", "the program", "the trace under a guessed mount", "control: the evidence index"],
                           "reply": json.dumps(h("run_python", code=SANDBOX_PROBE % (paths,)))[:1500]}
        finally:
            h.close()
        if scores[cond].get("result") is None:
            why = f"stopped: the {cond} score gave no result ({scores[cond].get('detail')})"
            break
    ports = subprocess.run(["ss", "-ltn"], capture_output=True, text=True, timeout=20).stdout
    out = {"run": d.name, "what": "engineering test of the trace recorder and of the F1 measurement block; a fixed open-loop program; negative verdicts are the expected result; not an acquisition and not part of any comparison",
           "authorized_by": budget["authorized_by"], "budget": budget, "protocol_sha256": proto["sha256"], "plan_sha256": R._sha(PLAN) if PLAN.exists() else None, "partition": PART, "order": list(ORDER), "episode_backend": episode,
           "program_sha256": R._sha(prog), "implementation_sha256": implementation(), "trace_limits": M9.TRACE_LIMITS, "scores": scores, "sandbox_probe": sandbox, "stopped": why or "both scores ran",
           "ports_busy_after": [p for p in (18080, 18081, 5655, 5656) if f"127.0.0.1:{p} " in ports], "episode_pointer_left": (IN.BENCH / "runs/_current.json").exists(),
           "meter_total": meter.since(0), "meter_head": meter.head(), "wall_s": round(time.time() - t, 1)}
    (d / "d0_raw.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


def implementation():
    return [{"file": f, "sha256": R._sha(ROOT / f)} for f in ("m9_d0.py", "m9_d0_host.py", "m9_trace_host.py", "m9_r1.py", "m8_insert_host.py", "m8_insert.py")]


# ------------------------------------------------------------------ analysis (CPU only)
def _policy(args):
    p = subprocess.run([str(IN.M3.POLICY_PY), "-c", HELPER, json.dumps(args)], capture_output=True, text=True, timeout=600)
    return json.loads(p.stdout) if p.returncode == 0 else {}


def _evidence(text):
    """A step's evidence string -> (step, {field: checksum}, summary or None)."""
    w = str(text).split(" ", 9)
    if len(w) < 9 or w[0] != "d0" or not w[1].isdigit():
        return None, {}, None
    try:
        tail = json.loads(w[9]) if len(w) == 10 else None
    except ValueError:
        tail = None
    return int(w[1]), dict(zip(CK_FIELDS, w[2:9])), tail


def _q(v):
    v = [x for x in v if isinstance(x, (int, float))]
    return {"n": len(v), "median": round(statistics.median(v), 4), "min": round(min(v), 4), "max": round(max(v), 4)} if v else {"n": 0}


def _strings(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from _strings(v)
    elif isinstance(o, str):
        yield o


def analyse(d):
    """Reads the run's files only. Every check is one of the rules of d0_plan.json; a stand-in run cannot pass."""
    d = Path(d)
    raw = json.loads((d / "d0_raw.json").read_text())
    plan = json.loads(PLAN.read_text())["tolerances"] if PLAN.exists() else {}
    proto, official = IN.protocol(), raw["episode_backend"] == "official"
    items, seeds = IN.items(PART, proto), proto["partitions"][PART]["seeds"]
    rec = {c: json.loads(Path(raw["scores"][c]["record"]).read_text()) if raw["scores"].get(c, {}).get("record") else None for c in ORDER}
    rows = {c: {x["item"]: x for x in (rec[c] or {}).get("items", [])} for c in ORDER}
    both = bool(rec["off"] and rec["on"]) and all(len(rows[c]) == 4 for c in ORDER)
    tdir = d / "traces" / LABEL["on"]
    meta = {i: json.loads((tdir / f"{i}.json").read_text()) for i in items if (tdir / f"{i}.json").exists()}
    num = {i: json.loads(gzip.decompress((tdir / f"{i}.numeric.json.gz").read_bytes())) for i in items if (tdir / f"{i}.numeric.json.gz").exists()}
    timing = {i: json.loads((d / "recorder_timing" / LABEL["on"] / f"{i}.json").read_text()) for i in items if (d / "recorder_timing" / LABEL["on"] / f"{i}.json").exists()}
    runs = {c: {i: x["official"].get("run_dir") for i, x in rows[c].items()} for c in ORDER}
    np_out = _policy({"frames": [str(tdir / f"{i}.frames.npz") for i in items if (tdir / f"{i}.frames.npz").exists()],
                      "recordings": [str(Path(v) / "trajectory.npz") for c in ORDER for v in runs[c].values() if v] if official else []})
    frames = {i: np_out.get(str(tdir / f"{i}.frames.npz"), {}) for i in items}
    simrec = {c: {i: np_out.get(str(Path(v) / "trajectory.npz"), {}) if v else {} for i, v in runs[c].items()} for c in ORDER}
    flat = [c for step in SCRIPT for c in step]
    per, C = {}, {}
    # ---- the two runs side by side
    same = ("category", "ended", "success", "commands", "validated_commands", "chunks", "last_chunk", "rejected", "peak_force_band")
    eq, pose, summary = {}, {}, {}
    for i in items:
        a, b = rows["off"].get(i), rows["on"].get(i)
        if not a or not b:
            continue
        sa, sb = _evidence(a["evidence"])[2] or {}, _evidence(b["evidence"])[2] or {}
        ma, mb = M9.measurements(a), M9.measurements(b)
        pa, pb = a["official"].get("progress") or {}, b["official"].get("progress") or {}
        summary[i] = {"off": sa, "on": sb}
        eq[i] = {"scorer_row_fields_identical": all(a.get(k) == b.get(k) for k in same), "differing_fields": [k for k in same if a.get(k) != b.get(k)],
                 "f1_fields_identical": {k: ma[k] == mb[k] for k in ("official_outcome", "depth_mm", "engaged", "press_fit_engaged", "commands", "chunks", "program_declared", "declaration_check")},
                 "peak_force_n": [ma["peak_force_n"], mb["peak_force_n"]], "s_above": [[ma[k] for k in ("s_above_15N", "s_above_30N", "s_above_60N")], [mb[k] for k in ("s_above_15N", "s_above_30N", "s_above_60N")]],
                 "final_lateral_and_height_difference_mm": [round(1000 * abs(pa[k] - pb[k]), 4) if all(type(p.get(k)) in (int, float) for p in (pa, pb)) else None for k in ("xy_dist_m", "z_disp_m")],
                 "probe": [sa.get("probe"), sb.get("probe")]}
        if sa.get("p0") and sb.get("p0") and len(sa.get("d", [])) == len(CHECKPOINTS) == len(sb.get("d", [])):
            pose[i] = {"start_um": [abs(x - y) for x, y in zip(sa["p0"], sb["p0"])], **{f"obs{k}_um": [abs(x - y) for x, y in zip(sa["d"][n], sb["d"][n])] for n, k in enumerate(CHECKPOINTS)},
                       "commanded_displacement_error_um": {c: [max(abs(v - w) for v, w in zip(s["d"][n], want)) for n, want in enumerate(([0, -3000, 0], [2000, -3000, 2000], [0, 0, 0]))] for c, s in (("off", sa), ("on", sb))},
                       "first_observation_elapsed_s": [sa["e"][0], sb["e"][0]], "last_observation_elapsed_s": [sa["e"][-1], sb["e"][-1]], "wrench_force_max_and_last_n": [[v / 100 for v in sa["f"]], [v / 100 for v in sb["f"]]],
                       "soft_force_n": [sa.get("s"), sb.get("s")]}
    tol = plan.get("pose_um", {})
    C["01_both_scores_ran_4_official_episodes_each"] = both and official and all(rec[c]["episode_backend"] == "official" and rec[c]["episodes_started"] == 4 and rec[c]["infrastructure_error"] is None for c in ORDER)
    C["02_same_program_protocol_seeds_and_scoring_files"] = both and rec["off"]["program_sha256"] == rec["on"]["program_sha256"] == raw["program_sha256"] and rec["off"]["protocol_sha256"] == rec["on"]["protocol_sha256"] == proto["sha256"] and all(
        [x["seed"] for x in rec[c]["items"]] == seeds and rec[c]["scoring_files_sha256"] == {f.name: R._sha(f) for f in IN.EVAL_FILES} for c in ORDER)
    C["03_commands_executed_as_scripted_in_both_runs"] = both and all(x["commands"] == x["validated_commands"] == N_CMD and x["chunks"] == len(SCRIPT) and x["ended"] in ("failed", "motion_stopped") for c in ORDER for x in rows[c].values())
    C["04_official_outcome_and_every_discrete_field_identical"] = len(eq) == 4 and all(e["scorer_row_fields_identical"] and all(e["f1_fields_identical"].values()) for e in eq.values())
    C["05_agent_facing_feedback_identical_apart_from_the_added_block"] = both and _plain(raw["scores"]["off"]["result"]) == _plain(raw["scores"]["on"]["result"]) and "trusted_measurements" not in json.dumps(raw["scores"]["off"]["result"])
    C["06_start_pose_within_the_archived_run_to_run_spread_x10"] = len(pose) == 4 and all(max(p["start_um"]) <= tol.get("start", -1) for p in pose.values())
    C["07_free_space_checkpoints_within_tolerance"] = len(pose) == 4 and all(max(p[f"obs{k}_um"]) <= tol.get("free_space", -1) for p in pose.values() for k in CHECKPOINTS[:3])
    C["08_pose_after_the_guarded_descent_within_tolerance"] = len(pose) == 4 and all(max(p[f"obs{CHECKPOINTS[3]}_um"]) <= tol.get("after_contact", -1) for p in pose.values())
    C["09_same_force_band_and_safety_relevant_flags"] = len(eq) == 4 and all(rows["off"][i]["peak_force_band"] == rows["on"][i]["peak_force_band"] and rows["off"][i]["official"]["metrics"].get("arm_collision_s") == rows["on"][i]["official"]["metrics"].get("arm_collision_s")
                                                                          for i in eq)
    # ---- the retained traces against what the capability saw and what the scorer recorded
    for i in items:
        m, n, x, fr = meta.get(i), num.get(i), rows["on"].get(i), frames.get(i, {})
        if not (m and n and x):
            continue
        dec = [_evidence(z["evidence"]) for z in m["decisions"]]
        sums = [{"eef_pose": ck_floats(n["obs_eef_pose"][k]), "joint_angles": ck_floats(n["obs_joint_angles"][k]), "wrench": ck_floats(n["obs_wrench"][k]), "tip_force_n": ck_floats(n["obs_tip_force_n"][k])} for k in range(len(n["obs_elapsed_s"]))]
        kf = m.get("keyframe_observations") or []
        per[i] = {"observations": m["observations"], "decisions": len(dec), "decision_steps_in_order": [z[0] for z in dec] == list(range(len(dec))), "decision_observation_index_in_order": [z["observation"] for z in m["decisions"]] == list(range(len(dec))),
                  "numeric_rows": len(sums), "numeric_checksums_equal_the_capability's": len(sums) == len(dec) and all(dec[k][1].get(f) == s[f] for k, s in enumerate(sums) for f in s),
                  "elapsed_and_host_time_increase": all(b > a for a, b in zip(n["obs_elapsed_s"], n["obs_elapsed_s"][1:])) and all(b > a for a, b in zip(n["obs_t"], n["obs_t"][1:])),
                  "decisions_statuses": [z["status"] for z in m["decisions"]][-2:], "decision_action_counts_as_scripted": [z["actions"] for z in m["decisions"]] == [len(c) for c in SCRIPT[:len(dec) - 1]] + [None],
                  "last_decision_is_the_scorer_row_evidence": m["decisions"][-1]["evidence"] == x["evidence"], "commands": m["commands"], "commands_equal_scorer_row": m["commands"] == x["commands"] and len(m["chunks"]) == x["chunks"],
                  "command_rows_equal_the_script": n["commands"] == [[float(v) for v in r] for r in flat[:len(n["commands"])]], "command_chunk_index_as_scripted": n["command_chunk"] == [k for k, c in enumerate(SCRIPT) for _ in c][:len(n["commands"])],
                  "chunks_follow_their_observation": n["chunk_after_observation"] == list(range(len(m["chunks"]))) and all(a < b for a, b in zip(n["chunk_t_start"], n["chunk_t_end"])) and all(
                      n["obs_t"][k] < n["chunk_t_start"][k] and n["chunk_t_end"][k] < n["obs_t"][k + 1] for k in range(min(len(m["chunks"]), len(n["obs_t"]) - 1))),
                  "chunk_statuses": sorted({c["status"] for c in m["chunks"]}), "last_chunk_equals_scorer_row": (m["chunks"][-1]["status"], m["chunks"][-1]["reason"]) == (x["last_chunk"]["status"], x["last_chunk"]["reason"]) if m["chunks"] else False,
                  "keyframe_observations": kf, "keyframes_as_planned": kf == sorted({k for k in M9.TRACE_LIMITS["keyframe_observations"] if k < m["observations"]} | {m["observations"] - 1}),
                  "keyframe_arrays": len(fr), "keyframe_shapes_ok": bool(fr) and all(v[0] == [*IN.BOUNDS["image_hw"], 3] and v[1] == "uint8" for v in fr.values()),
                  "keyframe_checksums_equal_the_capability's": bool(fr) and len(fr) == 3 * len(kf) and all(fr.get(f"o{k:03d}_{c}", [0, 0, None])[2] == dec[k][1].get(c) for k in kf for c in CK_FIELDS[:3]),
                  "ended_by": m["ended_by"], "official_verdict_read": m["official_verdict_read"], "recorder_fault": m["recorder_fault"], "dropped": m["dropped"], "files": m["files"], "limits_equal_the_frozen_ones": m["limits"] == M9.TRACE_LIMITS,
                  "bytes": {k: v["bytes"] for k, v in m["files"].items()} | {"text": (tdir / f"{i}.json").stat().st_size}, "no_seed_or_path_in_text": str(x["seed"]) not in json.dumps({k: v for k, v in m.items() if k != "decisions"}) and "/home" not in json.dumps(m) and "run_dir" not in json.dumps(m),
                  "boundary_scan_of_text": B.scan_obj({k: v for k, v in m.items() if k != "decisions"}), "observed_wrench_force_max_n": round(max((sum(v * v for v in w[:3]) ** 0.5 for w in n["obs_wrench"]), default=0.0), 3),
                  "scorer_peak_force_n": x["official"]["metrics"].get("peak_tool_force_n")}
    full = lambda p: p["observations"] == p["decisions"] == p["numeric_rows"] and p["decision_steps_in_order"] and p["decision_observation_index_in_order"]  # noqa: E731
    C["10_every_scored_episode_has_a_complete_trace"] = len(per) == 4 and all(full(p) and p["ended_by"] == "stop" and p["official_verdict_read"] is True and p["recorder_fault"] is None and p["dropped"] == [] and set(p["files"]) == {"numeric.json.gz", "frames.npz"} for p in per.values())
    C["11_observation_contents_equal_what_the_capability_was_given_in_order"] = len(per) == 4 and all(p["numeric_checksums_equal_the_capability's"] and p["elapsed_and_host_time_increase"] for p in per.values())
    C["12_executed_commands_and_chunks_equal_the_script_and_the_scorer_record"] = len(per) == 4 and all(p["command_rows_equal_the_script"] and p["command_chunk_index_as_scripted"] and p["commands_equal_scorer_row"] and p["chunks_follow_their_observation"] and p["last_chunk_equals_scorer_row"] for p in per.values())
    C["13_capability_decisions_recorded_in_order"] = len(per) == 4 and all(p["decision_action_counts_as_scripted"] and p["last_decision_is_the_scorer_row_evidence"] for p in per.values())
    C["14_keyframes_belong_to_the_observation_they_are_filed_under"] = len(per) == 4 and all(p["keyframes_as_planned"] and p["keyframe_shapes_ok"] and p["keyframe_checksums_equal_the_capability's"] for p in per.values())
    C["15_storage_within_the_limits_and_nothing_left_over"] = len(per) == 4 and all(sum(p["bytes"].values()) <= M9.TRACE_LIMITS["episode_bytes"] and p["limits_equal_the_frozen_ones"] for p in per.values()) and sorted(
        f.name for f in tdir.glob("*")) == sorted(f"{i}.{e}" for i in items for e in ("json", "numeric.json.gz", "frames.npz")) and sorted(f.name for f in (d / "traces").glob("*")) == [LABEL["on"]] and not any(True for c in ORDER for _ in (d / "records" / c / "_work").glob("*/*"))
    C["16_trace_text_holds_no_seed_no_path_and_no_scan_finding"] = len(per) == 4 and all(p["no_seed_or_path_in_text"] and p["boundary_scan_of_text"] == [] for p in per.values())
    # ---- the scorer's measurements
    fd = {}
    for c in ORDER:
        for i, x in rows[c].items():
            mt, s = x["official"].get("metrics") or {}, simrec[c].get(i) or {}
            t = [mt.get(f"time_above_{k}n_s") for k in (15, 30, 60)]
            ok = all(type(v) in (int, float) for v in t)
            fd[f"{c}/{i}"] = {"s_above_15_30_60": t, "episode_simulation_time_s": s.get("sim_time_s"), "benchmark_wall_s_upper_bound": round(x["wall_s"], 1), "peak_tool_force_n": mt.get("peak_tool_force_n"),
                              "ordered": ok and t[2] <= t[1] <= t[0], "within_simulation_time": valid_force_durations(*t, s.get("sim_time_s")),
                              "recording_sampled_peak_n": s.get("sampled_peak_n"), "recording_sampled_s_above": s.get("sampled_s_above"), "recording_sample_period_s": s.get("sample_period_s")}
    C["17_force_durations_ordered_and_within_the_episode's_simulation_time"] = len(fd) == 8 and all(v["ordered"] and v["within_simulation_time"] for v in fd.values())
    C["18_depth_in_metres_within_0_to_25_mm_and_engagement_flags_boolean"] = both and all(type((x["official"].get("progress") or {}).get("insertion_depth_m")) in (int, float) and 0.0 <= x["official"]["progress"]["insertion_depth_m"] <= 0.025 + 1e-9
                                                                                         and type(x["official"]["progress"].get("engaged")) is bool and type(x["official"]["progress"].get("press_engaged")) is bool for c in ORDER for x in rows[c].values())
    C["19_scorer_peak_force_not_below_any_force_the_capability_observed"] = len(per) == 4 and all(type(p["scorer_peak_force_n"]) in (int, float) and p["scorer_peak_force_n"] + plan.get("peak_vs_observed_n", 0) >= p["observed_wrench_force_max_n"] for p in per.values())
    # ---- the F1 block on the live record, and isolation
    block = (((raw["scores"].get("on") or {}).get("result") or {}).get("outcomes") or {}).get("trusted_measurements") or {}
    journal = [json.loads(l) for l in (d / "feedback/d0.jsonl").read_text().splitlines()] if (d / "feedback/d0.jsonl").exists() else []
    words = " ".join(_strings(block))
    C["20_f1_block_built_from_the_live_record_equals_an_independent_reading"] = bool(rec["on"]) and block.get("status") == "ok" and block == M9.rich_block(rec["on"]) and block.get("items") == {i: _independent(x) for i, x in rows["on"].items()} and len(journal) == 1 and journal[0]["status"] == "ok" and journal[0]["record_sha256"] == R._sha(raw["scores"]["on"]["record"])
    C["21_f1_block_has_no_path_seed_error_text_withheld_field_or_scan_finding"] = bool(block.get("items")) and "/" not in json.dumps(block.get("items")) and "/home" not in words and "run_dir" not in words and not any(str(s) in json.dumps(block.get("items")) for s in seeds) and B.scan_obj(block) == [] and not any(
        k in json.dumps(block.get("items")) for k in M9.WITHHELD) and len(json.dumps(block)) <= M9.RICH_MAX_CHARS and all(tuple(v) == M9.FIELDS for v in block["items"].values())
    probes = [e["probe"] for e in eq.values()]
    n_probe = len(probed(d)) + 2
    C["22_capability_sandbox_opened_nothing_but_its_control_in_either_run"] = len(probes) == 4 and all(p is not None and len(p) == n_probe and p[0] == "R" and set(p[1:]) <= {"N", "P"} for pair in probes for p in pair)
    C["23_analysis_sandbox_opened_nothing_but_its_evidence"] = "SEES [False, False, False, False, False, False, False, True]" in str((raw.get("sandbox_probe") or {}).get("reply"))
    C["24_clean_shutdown_and_resources_within_the_authorization"] = both and all(x["official"].get("cleanup_ok") for c in ORDER for x in rows[c].values()) and not raw["ports_busy_after"] and not raw["episode_pointer_left"] and raw["meter_total"]["not_ok"] == 0 and raw["meter_total"]["simulator_runs"] == 8 and (
        raw["meter_total"]["api_usd"] == 0 and raw["meter_total"]["model_calls"] == 0 and raw["meter_total"]["gpu_h"] <= raw["budget"]["gpu_h"])
    # ---- measured overhead and storage
    over = {}
    for i, tm in timing.items():
        g = lambda k: tm.get(k, 0.0)  # noqa: E731
        n_obs = max(1, tm.get("outer_observe_n", 1))
        over[i] = {"start_s": round(g("outer_start_s") - g("inner_start_s"), 6), "observe_total_s": round(g("outer_observe_s") - g("inner_observe_s"), 6), "observe_per_observation_ms": round(1000 * (g("outer_observe_s") - g("inner_observe_s")) / n_obs, 4),
                   "execute_total_s": round(g("outer_execute_s") - g("inner_execute_s"), 6), "decisions_total_s": round(g("outer_cell_s") - g("inner_cell_s"), 6), "post_verdict_write_s": round(g("outer_stop_s") - g("inner_stop_s"), 6)}
        over[i]["before_the_verdict_s"] = round(over[i]["start_s"] + over[i]["observe_total_s"] + over[i]["execute_total_s"] + over[i]["decisions_total_s"], 6)
        over[i]["total_s"] = round(over[i]["before_the_verdict_s"] + over[i]["post_verdict_write_s"], 6)
    wall = {i: [rows["off"][i]["wall_s"], rows["on"][i]["wall_s"]] for i in items if i in rows["off"] and i in rows["on"]}
    by_kind = {k: [p["bytes"].get(k) for p in per.values()] for k in ("numeric.json.gz", "frames.npz", "text")}
    measured = {"recorder_overhead_per_episode_s": over, "summary": {k: _q([o[k] for o in over.values()]) for k in ("before_the_verdict_s", "observe_per_observation_ms", "post_verdict_write_s", "total_s")},
                "episode_wall_s_off_on": wall, "episode_wall_s": {c: _q([w[n] for w in wall.values()]) for n, c in enumerate(ORDER)}, "episode_wall_difference_on_minus_off_s": _q([w[1] - w[0] for w in wall.values()]),
                "score_wall_s": {c: (raw["scores"].get(c) or {}).get("wall_s") for c in ORDER}, "start_s": {c: _q([x["official"].get("start_s") for x in rows[c].values()]) for c in ORDER}, "stop_s": {c: _q([x["official"].get("stop_s") for x in rows[c].values()]) for c in ORDER},
                "storage_bytes_per_episode": {k: _q(v) for k, v in by_kind.items()}, "storage_bytes_per_episode_total": _q([sum(p["bytes"].values()) for p in per.values()]),
                "keyframe_bytes_per_keyframe_observation": _q([p["bytes"].get("frames.npz", 0) / max(1, len(p["keyframe_observations"])) for p in per.values()]), "trace_directory_bytes": sum(f.stat().st_size for f in tdir.rglob("*") if f.is_file()) if tdir.is_dir() else 0,
                "note": "the wall-time difference between the two runs mixes the recorder with the run-to-run variation of start and stop; the recorder's own cost is the clocked figure"}
    rep = {"run": raw["run"], "episode_backend": raw["episode_backend"], "plan_sha256": raw["plan_sha256"], "raw_sha256": R._sha(d / "d0_raw.json"), "program_sha256": raw["program_sha256"], "script": {"observations": N_OBS, "commands": N_CMD, "chunks": len(SCRIPT), "keyframe_observations": KEYFRAMES},
           "recorder_off_against_on": {"per_item": eq, "pose_differences": pose, "program_summaries": summary}, "traces": per, "force_durations": fd, "f1_block": block, "feedback_journal": journal, "probe_legend": ["control: a file the sandbox must show", *probed(d), "connection to the motion server"],
           "sandbox_probe": raw.get("sandbox_probe"), "measured": measured, "meter_total": raw["meter_total"], "checks": C, "pass": all(C.values())}
    (d / "d0_report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    return rep


def _plain(result):
    """An agent-facing score reply without the added block and without the program's own evidence text (which carries timing)."""
    r = json.loads(json.dumps(result or {}))
    (r.get("outcomes") or {}).pop("trusted_measurements", None)
    for v in ((r.get("outcomes") or {}).get("items") or {}).values():
        v.pop("evidence", None)
    return r


def _independent(row):
    """The approved fields read from a scorer row a second time, written separately from m9_r1.measurements."""
    off = row.get("official") or {}
    p, m = off.get("progress") or {}, off.get("metrics") or {}
    num = lambda v, nd=1: round(v, nd) if type(v) in (int, float) else "unavailable"  # noqa: E731
    dep = p.get("insertion_depth_m")
    said = "success" if row.get("ended") == "completed" else "failure" if row.get("ended") == "failed" else "none"
    return {"official_outcome": row.get("category", "unavailable"), "depth_mm": round(round(dep * 1000 / 0.5) * 0.5, 1) if type(dep) in (int, float) else "unavailable", "engaged": p.get("engaged") if type(p.get("engaged")) is bool else "unavailable",
            "press_fit_engaged": p.get("press_engaged") if type(p.get("press_engaged")) is bool else "unavailable", "peak_force_n": num(m.get("peak_tool_force_n")), "s_above_15N": num(m.get("time_above_15n_s")), "s_above_30N": num(m.get("time_above_30n_s")),
            "s_above_60N": num(m.get("time_above_60n_s")), "commands": row.get("commands"), "chunks": row.get("chunks"), "episode_s": num(row["wall_s"] - off["stop_s"], 0) if type(off.get("stop_s")) in (int, float) else "unavailable", "program_declared": said,
            "declaration_check": "no_declaration" if said == "none" else "unavailable" if type(off.get("success")) is not bool else "agree" if (said == "success") == off["success"] else "false_success" if said == "success" else "false_failure"}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "run":
        d0(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "analyse":
        r = analyse(OUT / sys.argv[2])
        sys.stderr.write(json.dumps({"checks": r["checks"], "pass": r["pass"]}, indent=1) + "\n")
    elif sys.argv[1:] == ["plan"]:
        if PLAN.exists():
            sys.exit("the plan exists; it is written once, before the run")
        PLAN.write_text(json.dumps(plan(), indent=1) + "\n")
    else:
        sys.exit(__doc__)
