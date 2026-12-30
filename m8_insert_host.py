#!/usr/bin/env python3
"""SCALE001-M8-R1 insertion tool host (policy environment; started by m8_insert.ToolHost with an allowlisted
environment, never a credential). The M3 tool host (scale001_m3_toolhost.py, unchanged, imported) supplies the analysis
sandbox; this file adds the insertion runtime, its trusted scorer and the scorer records.

  {"op": "bounds"}                                  -> {"bounds": m8_insert.BOUNDS}
  {"op": "run_python", "code": str}                 -> M3 analysis sandbox, /evidence = this partition's evidence
  {"op": "check", "program", "case", "work"}        -> reset + first step on recorded inputs, chunk validated; no simulator
  {"op": "collect"}                                 -> writes /evidence inputs (history, first observation) per item
  {"op": "score", "program", "label"}               -> runs the capability on every item of THIS partition; returns
                                                       categories only; the full rows go to a write-once scorer record
  {"op": "smoke", "gpu_h_cap", "work"}              -> adapter smoke test (official episodes only)

The host serves exactly one partition (M8_INSERT_PARTITION) of one protocol file. Official evaluation seeds and the
demonstration seed range are refused when the protocol is loaded.

EPISODES. `official`: the installed benchmark through its own entry points only: episode_ctl.py start / stop / abort
(simulator, guarded motion server, observation server, per-episode RPC token, the simulator's success test),
stack/get_observation.py, stack/terminal_command.py, stack/agent_request.py. This host never calls a sim_* RPC, never
reads task.json, metrics.jsonl or the state recording, and passes none of them to the capability. UNVERIFIED until the
smoke test has run: no simulator was started when this file was written, so the mapping of the observation client's
output onto the capability's observation is taken from the benchmark's source and prompt, not from a run.
`fake`: a CPU stand-in with invented contact behaviour, for protocol tests only. A record made with it says so and the
real evaluator refuses it."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import scale001_m3_toolhost as TH  # noqa: E402  (redirects library prints to stderr; replies on TH.OUT)
import numpy as np  # noqa: E402
import scale001_m3_runtime as RT  # noqa: E402
import m8_insert as IN  # noqa: E402

PART, EPISODE, LABEL = os.environ.get("M8_INSERT_PARTITION", ""), os.environ.get("M8_INSERT_EPISODE", "official"), os.environ.get("M8_INSERT_LABEL", "insert")
RECORDS, EVIDENCE = Path(os.environ.get("M8_INSERT_RECORDS", "/nonexistent")), Path(os.environ.get("M8_INSERT_EVIDENCE", "/nonexistent"))
TH.EVIDENCE = EVIDENCE
B = IN.BOUNDS
BENCH, STACK = IN.BENCH, IN.BENCH / "stack"
PY = BENCH / ".venv/bin/python"
PORTS = (18080, 18081, 5655, 5656)
OBS = IN.OBS_REQUEST
INSTRUCTION = "insert the peg held in the gripper fully into the hole"
PROJECT_CEILING_GB, DISK_MARGIN_GB, PEAK_GB = 45.0, 20.0, 0.5


class Infra(Exception):
    """The episode could not be run for a reason that is not the capability's (start, observation, stop, cleanup)."""


def _proto():
    p = IN.protocol(os.environ["M8_INSERT_PROTOCOL"])
    if PART not in IN.PARTITIONS:
        raise IN.ProtocolError(f"partition {PART!r} is not served by an insertion host")
    return p, dict(zip(IN.items(PART, p), p["partitions"][PART]["seeds"]))


# ------------------------------------------------------------------ episodes
class FakeEpisode:
    """CPU protocol stand-in. The hole is at an offset that depends on the seed; a peg that is pushed down within
    2.5 mm of it goes in. Not physics; never evidence about insertion."""
    backend = "fake"

    def start(self, seed, work):
        self.hole = [((seed * 37) % 7 - 3) * 0.002, ((seed * 53) % 5 - 2) * 0.002]
        self.pos, self.soft, self.peak, self.t0, self.n = [0.0, 0.0, 0.03], 10.0, 0.0, time.time(), 0
        self.last = {"status": "completed", "reason": ""}

    def observe(self):
        img = np.full((B["image_hw"][0], B["image_hw"][1], 3), 40, np.uint8)
        fz = 5.0 if self.pos[2] <= 0 and not self._over() else 0.0
        x, y, z = self.pos                                                # world; the pose is reported in base coordinates like the real one: base (x, y, z) = world (x, -z, y)
        return {"wrench": np.array([0.0, 0.0, fz, 0.0, 0.0, 0.0]), "eef_pose": np.array([x, -z, y, 0.0, 0.0, 0.0]), "joint_angles": np.zeros(7), "soft_force_n": np.float64(self.soft),
                "tip": {"force_n": np.array([0.0, 0.0, fz]), "torque_available": np.bool_(False), "torque_native": {"left": np.zeros(3), "right": np.zeros(3)}, "lever_arm_torque_nm": np.zeros(3),
                        "pad_gap_m": np.float64(0.005), "sample_skew_s": np.float64(0.0)},
                "motion": {"ready": np.bool_(True), "homed": np.bool_(True), "mode": "cartesian_impedance", "fault": ""},
                "images": {"head": img, "left_wrist": img, "right_wrist": img}, "elapsed_s": np.float64(round(time.time() - self.t0, 2))}

    def _over(self):
        return abs(self.pos[0] - self.hole[0]) < 0.0025 and abs(self.pos[1] - self.hole[1]) < 0.0025

    def execute(self, rows):
        for r in rows:
            self.n += 1
            self.soft = r[7] or self.soft
            self.pos = [self.pos[0] + r[0], self.pos[1] + r[1], self.pos[2] + r[2]]
            floor = -0.025 if self._over() else 0.0
            if self.pos[2] < floor:
                self.pos[2], self.peak = floor, max(self.peak, self.soft)
        self.last = {"status": "completed", "reason": ""}
        return self.last

    def stop(self):
        depth = max(0.0, -self.pos[2])
        return {"success": depth >= 0.024, "progress": {"insertion_depth_m": depth}, "metrics": {"peak_tool_force_n": self.peak, "arm_collision_s": 0.0}, "ended_by": "host", "cleanup_ok": True}

    abort = stop


def _run(argv, timeout, cwd=None, env=None):
    p = subprocess.Popen([str(a) for a in argv], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(cwd or BENCH), env=env, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:                                     # its text holds the argv (and so the seed): never passed on
        try:
            os.killpg(p.pid, 9)                                           # the command and what it started in its own session (the servers detach themselves; abort stops those)
        except ProcessLookupError:
            pass
        p.communicate()
        raise Infra(f"benchmark command {Path(str(argv[1])).name} timed out after {timeout} s") from None
    return p.returncode, out, err


def _fx(v):
    """A number as a fixed-point argument. str(-5e-05) is '-5e-05', which the client's argument parser takes for an option and refuses."""
    return format(float(v), ".9f")


def _json(out):
    """The JSON object a benchmark client printed (terminal_command.py prints it indented over many lines, the others on one)."""
    for text in (out.strip(), (out.strip().splitlines() or [""])[-1]):
        try:
            v = json.loads(text)
        except ValueError:
            continue
        if isinstance(v, dict):
            return v
    return None


def _ports_busy():
    out = subprocess.run(["ss", "-ltn"], capture_output=True, text=True, timeout=20).stdout
    return [p for p in PORTS if f"127.0.0.1:{p} " in out]


def _image(f):
    """One camera file as the capability's RGB array. The file must be a real file of the camera's native size."""
    import cv2
    a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED) if f.is_file() and not f.is_symlink() else None
    if a is None or a.dtype != np.uint8 or a.shape != (*IN.SOURCE_IMAGE_HW, 3):
        raise Infra(f"camera file {f.name}: expected an 8-bit {IN.SOURCE_IMAGE_HW[1]}x{IN.SOURCE_IMAGE_HW[0]} colour image, got {None if a is None else (a.dtype.name, a.shape)}")
    return cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2RGB), (B["image_hw"][1], B["image_hw"][0]), interpolation=cv2.INTER_AREA)   # same 4:3 aspect; no calibration is exposed that a resize could contradict


def capability_observation(raw, folder, declared=None):
    """get_observation.py's result -> what a capability may see: IN.project_observation (allowlist + validation), then
    the three camera files from `folder`. `declared` (live runs) is the folder the client must have written them to."""
    try:
        p = IN.project_observation(raw)
    except IN.ObservationError as e:
        raise Infra(f"observation: {e}") from None
    if declared is not None and any(Path(raw["observations"][k]).resolve().parent != Path(declared).resolve() for k in IN.CAMERAS.values()):
        raise Infra("observation: a camera file is not in this episode's observation folder")
    t = p["tip"]
    return {"wrench": np.array(p["wrench"]), "eef_pose": np.array(p["eef_pose"]), "joint_angles": np.array(p["joint_angles"]),
            "tip": {"force_n": np.array(t["force_n"]), "torque_available": np.bool_(t["torque_available"]), **({"torque_nm": np.array(t["torque_nm"])} if t["torque_available"] else {}),
                    "torque_native": {k: np.array(v) for k, v in t["torque_native"].items()}, "lever_arm_torque_nm": np.array(t["lever_arm_torque_nm"]),
                    "pad_gap_m": np.float64(t["pad_gap_m"]), "sample_skew_s": np.float64(t["sample_skew_s"])},
            "motion": {k: (v if isinstance(v, str) else np.bool_(v)) for k, v in p["motion"].items()},
            "images": {cam: _image(Path(folder) / name) for cam, name in p["image_files"].items()}}


class OfficialEpisode:
    """One episode of the installed benchmark, through its own scripts. Counted nowhere in the benchmark's own
    success / fail counters (run group diag_*), and never on an official seed (refused when the protocol is loaded)."""
    backend = "official"

    def prepare(self):
        """Wire the two installed environments to the names the benchmark's scripts expect (idempotent; nothing is installed)."""
        for link, target in ((BENCH / ".venv", IN.EXT / "m5/venv_harness"), (BENCH / ".venv_sim", IN.EXT / "m5/venv_sim")):
            if not link.exists():
                link.symlink_to(target)
        for d in (STACK / "docs", STACK / "tmp", BENCH / "runs"):
            d.mkdir(exist_ok=True)

    def start(self, seed, work):
        import scale001_m4_simguard as SG
        busy = SG.busy() or (f"ports busy {_ports_busy()}" if _ports_busy() else None) or ("an episode is already registered" if (BENCH / "runs/_current.json").exists() else None)
        if busy:
            raise Infra(f"simulator guard: {busy}")
        self.prepare()
        self.work, self.soft, self.t0 = Path(work), None, time.time()
        self.env = {**os.environ, "SIM_RUN_GROUP": f"diag_scale001_{PART}"}
        try:                                                              # from here on this host owns the episode: any failure aborts it
            rc, out, err = _run([PY, "episode_ctl.py", "start", "--task", IN.TASK_ID, "--seed", seed, "--time-limit-min", B["episode_wall_s"] / 60 + 2], IN.START_TIMEOUT_S, env=self.env)
            if rc != 0 or not (BENCH / "runs/_current.json").exists():
                sys.stderr.write(f"episode start failed: {(err or out)[-600:]}\n")
                raise Infra(f"episode start failed (exit {rc})")
            self.run = Path(json.loads((BENCH / "runs/_current.json").read_text())["run"])
            for target in ("robot_wrench", "tactile_wrench"):             # zeroed once, peg still and clear of contact (the benchmark's own request; each averages one second)
                rc, out, err = _run([PY, "agent_request.py", "calibrate-observation", "--target", target], 30, cwd=STACK)
                if rc != 0:
                    raise Infra(f"calibration of {target} failed (exit {rc})")
            rc, out, err = _run([PY, "terminal_command.py", "status"], 30, cwd=STACK)
            st = _json(out) or {}
            if rc != 0 or st.get("ready") is not True or st.get("fault") or type(st.get("soft_force_n")) not in (int, float) or st.get("hard_force_n") != IN.HARD_FORCE_N:
                raise Infra(f"motion server not ready or not at the expected hard threshold (exit {rc}, ready {st.get('ready')}, hard {st.get('hard_force_n')})")
            self.soft, self.start_s = float(st["soft_force_n"]), round(time.time() - self.t0, 1)
        except BaseException:
            self.abort()
            raise
        self.last, self.retries = {"status": "completed", "reason": ""}, 0

    def observe(self):
        raw = self.work / "obs_raw"
        rc, out, err = _run([PY, "get_observation.py", "--observations", *OBS, "--wrench", "tcp", "--tactile-reference", "connector", "--output-dir", raw], 60, cwd=STACK)
        r = _json(out)
        if r is None:
            raise Infra(f"observation client returned no JSON (exit {rc})")
        for attempt in range(3):                                          # a reading older than 0.5 s is reported as an error; unsynchronized 5 Hz cameras make that an ordinary event
            if r is not None and not r.get("errors"):
                break
            if attempt == 2 or r is None:
                break
            self.retries += 1
            time.sleep(1.0)
            rc, out, err = _run([PY, "get_observation.py", "--observations", *OBS, "--wrench", "tcp", "--tactile-reference", "connector", "--output-dir", raw], 60, cwd=STACK)
            r = _json(out)
        if r is None:
            raise Infra(f"observation client returned no JSON (exit {rc})")
        return {**capability_observation(r, raw / "latest", declared=raw / "latest"), "soft_force_n": np.float64(self.soft),
                "elapsed_s": np.float64(round(time.time() - self.t0, 2))}

    def execute(self, rows):
        for r in rows:
            if r[7]:
                rc, out, err = _run([PY, "agent_request.py", "set-soft-force", "--newtons", _fx(r[7])], 30, cwd=STACK)
                res = _json(out) or {}
                if rc != 0 or res.get("status") != "updated" or res.get("soft_force_n") != r[7]:      # refused when not idle, or not above the force bias, or not below the hard threshold
                    self.last = {"status": "failed", "reason": f"soft force request refused: {str(res.get('error') or '')[:50]}"}
                    return self.last
                self.soft = float(r[7])
            rc, out, err = _run([PY, "terminal_command.py", "delta", "--translation-m", *map(_fx, r[:3]), "--rotation-rad", *map(_fx, r[3:6]), "--frame", "world", "--duration", _fx(r[6]), "--wait"], r[6] + 60, cwd=STACK)
            res = _json(out)
            if res is None or res.get("status") not in ("completed", "failed", "cancelled"):      # the client prints the job; exit 1 with no job = the request was rejected or its outcome is unknown
                self.last = {"status": "failed", "reason": "rejected by the motion server or no result" if rc != 0 else "no job result"}
                return self.last
            self.last = {"status": res["status"] if rc == 0 or res["status"] != "completed" else "failed", "reason": str(res.get("reason") or res.get("fault") or "")[:80]}
            if self.last["status"] != "completed":
                return self.last
        return self.last

    def _cleanup(self):
        """The benchmark's stop script kills by pid file; this checks that the ports are really released."""
        for _ in range(30):
            if not _ports_busy():
                return True
            time.sleep(1)
        run = getattr(self, "run", None)
        group = BENCH / "runs" / f"diag_scale001_{PART}" / IN.TASK_ID
        dirs = ([run, BENCH / "runs/_aborted" / run.name] if run is not None else                # abort moves the run folder, pid files included
                [d for d in (group.glob("*") if group.is_dir() else []) if d.stat().st_mtime >= getattr(self, "t0", time.time()) - 1])      # a start that failed before the episode was registered
        for f in [f for d in dirs if d.is_dir() for f in d.glob("*.pid")]:
            try:
                os.kill(int(f.read_text().strip()), 9)
            except (OSError, ValueError):
                pass
        time.sleep(2)
        return not _ports_busy()

    def stop(self):
        t, rc, late = time.time(), None, False
        try:
            rc, out, err = _run([PY, "episode_ctl.py", "stop", "--reason", "scale001"], IN.STOP_TIMEOUT_S, env=self.env)
        except Infra:                                                     # stop writes result.json, stops the servers, THEN renders a video: a timeout there does not undo the verdict
            late = True
        ok = self._cleanup()
        f = self.run / "result.json"
        if not f.exists():
            if late:
                self.abort()
            raise Infra(f"no result.json after stop (exit {rc}, timed out {late}); cleanup_ok={ok}")
        res = json.loads(f.read_text())
        missing = [k for k in ("peak_tool_force_n", "arm_collision_s") if k not in (res.get("metrics") or {})] + [k for k in ("success",) if k not in res]
        if missing:                                                       # a safety figure that is absent is unknown, never zero
            raise Infra(f"result.json lacks {missing}; cleanup_ok={ok}")
        if res.get("platform_failure") or type(res["success"]) is not bool or res.get("ended_by") != "scale001":      # e.g. the benchmark's own time-limit monitor ended it underneath us
            raise Infra(f"result.json reports a platform failure, a non-boolean verdict, or was not ended by this host (ended_by {str(res.get('ended_by'))[:20]!r})")
        return {"success": res["success"], "progress": res.get("progress") or {}, "metrics": res.get("metrics") or {}, "ended_by": res.get("ended_by"), "cleanup_ok": ok, "stop_s": round(time.time() - t, 1),
                "stop_timed_out": late, "start_s": getattr(self, "start_s", None), "observation_retries": getattr(self, "retries", 0),
                "first_success_wall_s": res.get("first_success_wall_s"), "run_dir": str(self.run)}

    def abort(self):
        try:
            _run([PY, "episode_ctl.py", "abort", "--reason", "scale001 infrastructure"], 120, env=getattr(self, "env", None))
        except Infra:
            pass
        ok = self._cleanup()
        if not ok:
            sys.stderr.write("abort: simulator ports are still busy after cleanup\n")
        return {"cleanup_ok": ok}


def _episode():
    if EPISODE not in ("official", "fake"):
        raise Infra(f"unknown episode backend {EPISODE!r}")
    return OfficialEpisode() if EPISODE == "official" else FakeEpisode()


# ------------------------------------------------------------------ one capability, one episode
def _history():
    return {"instruction": INSTRUCTION, "limits": {k: np.asarray(v, dtype=np.float64) for k, v in B.items()}, "frames": {}}


def _cell(sb, call):
    return RT._cell(sb, f"print({RT.SENT!r} + __import__('json').dumps({call}))")


def run_episode(program, seed, work):
    """Returns the full trusted row of one episode. The verdict is the episode backend's own success test."""
    prog, work = Path(program), Path(work)
    (work / "obs").mkdir(parents=True, exist_ok=True)
    ep, sb, t0 = _episode(), None, time.time()
    row = {"ended": None, "detail": "", "commands": 0, "validated_commands": 0, "chunks": 0, "rejected": [], "last_chunk": None, "evidence": "", "compute_s": 0.0}
    ep.start(seed, work)
    try:
        sb = RT.open_sandbox([(prog.parent, "/cap"), (work / "obs", "/obs")], limits={"cell_timeout_s": B["call_timeout_s"]})
        RT.write_npz(work / "obs" / "history.npz", _history())
        res, err, _, wall = _cell(sb, f"cap_load('/cap/{prog.name}')")
        if not err:
            res, err, _, wall = _cell(sb, f"cap_reset({INSTRUCTION!r}, '/obs/history.npz')")
        if err:
            row.update(ended="capability_error", detail=err[-600:])
        while row["ended"] is None:
            left = B["episode_commands"] - row["commands"]
            if left <= 0 or time.time() - t0 >= B["episode_wall_s"] or row["compute_s"] >= B["episode_compute_s"]:
                row["ended"] = "command_budget" if left <= 0 else "time_limit" if time.time() - t0 >= B["episode_wall_s"] else "compute_budget"
                break
            o = ep.observe()
            RT.write_npz(work / "obs" / "obs.npz", {"step": row["commands"], "instruction": INSTRUCTION, **o})
            res, err, _, wall = _cell(sb, f"cap_step('/obs/obs.npz', {left})")
            row["compute_s"] += wall
            if err or not isinstance(res, dict):
                row.update(ended="capability_error", detail=(err or "no decision")[-600:])
                break
            row["evidence"] = str(res.get("evidence", ""))[:300]
            st, acts = res.get("status"), res.get("actions")
            if st not in IN.STATUSES:
                row.update(ended="capability_error", detail=f"invalid status {st!r}")
            elif st != "continue":
                row["ended"] = st
            else:
                bad = IN.validate_chunk(acts, left, B["episode_wall_s"] - (time.time() - t0)) if acts is not None else ["status 'continue' without actions"]
                if bad:
                    row.update(ended="rejected_action", rejected=bad)       # rejected BEFORE execution: nothing of the chunk reached the motion server
                else:
                    row["validated_commands"] += len(acts)
                    row["last_chunk"] = ep.execute(acts)
                    row["commands"] += len(acts)
                    row["chunks"] += 1
                    if row["last_chunk"]["status"] != "completed":       # the motion server has stopped the arm and released control: no observation exists until a new command,
                        row.update(ended="motion_stopped", detail=row["last_chunk"]["reason"])      # and this host sends none on its own. The verdict is read as the arm stands.
    except RT.CS.SandboxError as e:
        row.update(ended="capability_error", detail=f"sandbox: {e}"[-400:])
    except BaseException as e:                                            # infrastructure, a sandbox that cannot be built, a client fault: the episode is aborted, never left running
        ep.abort()
        if isinstance(e, Infra):
            raise
        sys.stderr.write(f"episode fault: {type(e).__name__}: {e}\n")
        raise Infra(f"episode fault ({type(e).__name__})") from None
    finally:
        if sb is not None:
            sb.close()
    off = ep.stop()
    prog_d = off.get("progress") if isinstance(off.get("progress"), dict) else {}
    cat = ("inserted" if off["success"] else "rejected_action" if row["ended"] == "rejected_action" else "capability_error" if row["ended"] == "capability_error" else "motion_stopped" if row["ended"] == "motion_stopped"
           else "time_limit" if row["ended"] in ("time_limit", "command_budget", "compute_budget") else "partly_inserted" if float(prog_d.get("insertion_depth_m") or 0) >= 0.003 else "not_inserted")
    peak = float((off.get("metrics") or {}).get("peak_tool_force_n") or 0.0)
    return {**row, "seed": seed, "category": cat, "success": bool(off["success"]), "peak_force_band": "below_15N" if peak < 15 else "15_to_30N" if peak < 30 else "30_to_60N" if peak < 60 else "above_60N",
            "official": off, "wall_s": round(time.time() - t0, 2), "episode_backend": ep.backend}


# ------------------------------------------------------------------ ops
def _guard():
    """Disk guards before any official episode (the M4 rule): 45 GB project ceiling, 20 GB physical margin."""
    if EPISODE != "official":
        return None
    import scale001_m4r1_driver as DRV
    free = shutil.disk_usage(str(IN.EXT)).free / 1e9
    if DRV.footprint_gb() + PEAK_GB > PROJECT_CEILING_GB or free - PEAK_GB < DISK_MARGIN_GB:
        return f"disk guard: footprint {DRV.footprint_gb():.2f} GB of {PROJECT_CEILING_GB}, physical free {free:.1f} GB (margin {DISK_MARGIN_GB})"
    return None


def collect():
    proto, seeds = _proto()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    done = []
    for item, seed in seeds.items():
        d, ep = EVIDENCE / item, _episode()
        d.mkdir(exist_ok=True)
        ep.start(seed, d / "_work")
        try:
            o = ep.observe()
        except BaseException:
            ep.abort()
            raise
        ep.abort()                                                       # an input recording is not an attempt: no verdict
        RT.write_npz(d / "history.npz", _history())
        RT.write_npz(d / "trigger_obs.npz", {"step": 0, "instruction": INSTRUCTION, **o})
        shutil.rmtree(d / "_work", ignore_errors=True)
        done.append(item)
    (EVIDENCE / "index.json").write_text(json.dumps({"task": IN.TASK_ID, "items": done, "files": ["history.npz", "trigger_obs.npz"]}, indent=1) + "\n")
    return {"items": done, "episode_backend": EPISODE}


def check(program, case, work):
    prog, d, work = Path(program), EVIDENCE / case, Path(work)
    if case not in _proto()[1] or not (d / "trigger_obs.npz").exists():
        return {"stage": "case", "error": "unknown case or its inputs were not collected"}
    (work / "obs").mkdir(parents=True, exist_ok=True)
    shutil.copy(d / "history.npz", work / "obs" / "history.npz")
    shutil.copy(d / "trigger_obs.npz", work / "obs" / "obs.npz")
    sb = None
    try:
        sb = RT.open_sandbox([(prog.parent, "/cap"), (work / "obs", "/obs")], limits={"cell_timeout_s": B["call_timeout_s"]})
        res, err, prints, _ = _cell(sb, f"cap_load('/cap/{prog.name}')")
        if err:
            return {"stage": "load", "error": err[-1500:], "prints": prints}
        res, err, prints, wall = _cell(sb, f"cap_reset({INSTRUCTION!r}, '/obs/history.npz')")
        if err:
            return {"stage": "reset", "error": err[-1500:], "prints": prints, "reset_wall_s": round(wall, 2)}
        res, err, prints2, wall2 = _cell(sb, f"cap_step('/obs/obs.npz', {B['episode_commands']})")
        if err or not isinstance(res, dict):
            return {"stage": "step", "error": (err or "no decision")[-1500:], "prints": (prints + prints2)[-1500:]}
        out = {"stage": "done", "status": res.get("status"), "evidence": str(res.get("evidence"))[:500], "n_actions": None if res.get("actions") is None else len(res["actions"]),
               "reset_wall_s": round(wall, 2), "step_wall_s": round(wall2, 2), "prints": (prints + prints2)[-1500:]}
        if res.get("status") not in IN.STATUSES:
            out["violations"] = [f"invalid status {res.get('status')!r}"]
        elif res.get("status") == "continue":
            out["violations"] = IN.validate_chunk(res.get("actions"), B["episode_commands"]) if res.get("actions") is not None else ["status 'continue' without actions"]
        return out
    except RT.CS.SandboxError as e:
        return {"stage": "sandbox", "error": str(e)[-800:]}
    finally:
        if sb is not None:
            sb.close()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score(program, label):
    """Every item of this host's partition. Returns categories; writes the full rows once to <records>/<label>.json and
    chains the record's hash into <records>/index.jsonl."""
    proto, seeds = _proto()
    if not all(c.isalnum() or c in "_-" for c in label) or not label:
        raise ValueError("label")
    RECORDS.mkdir(parents=True, exist_ok=True)
    rec_path = RECORDS / f"{label}.json"
    if rec_path.exists():
        raise FileExistsError("a scorer record is never overwritten")
    g = _guard()
    if g:
        return {"result": None, "detail": g, "wall_s": 0.0, "episodes": 0}
    t0, rows, infra, started, psha = time.time(), [], None, 0, _sha(program)
    for item, seed in seeds.items():
        started += 1
        try:
            rows.append({"item": item, **run_episode(program, seed, RECORDS / "_work" / label / item)})
        except Infra as e:
            infra = f"{item}: {e}"[:300]
            break
        finally:
            shutil.rmtree(RECORDS / "_work" / label / item, ignore_errors=True)
    n = len(seeds)
    counts = {}
    for r in rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    fb = None
    if infra is None:
        ins, part = counts.get("inserted", 0), counts.get("partly_inserted", 0)
        fb = {"criteria": {"inserted": {"value": round(ins / n, 4)}, "partly_or_better": {"value": round((ins + part) / n, 4)}}, "selection_D": round(1 - (ins + 0.25 * part) / n, 4), "eligible": True,
              "outcomes": {"counts": counts, "items": {r["item"]: {"outcome": r["category"], "ended": r["ended"], "commands": r["commands"], "last_chunk": r["last_chunk"], "peak_force_band": r["peak_force_band"],
                                                                 "rejected": r["rejected"][:3], "evidence": r["evidence"]} for r in rows}}}
    if infra is None and _sha(program) != psha:
        infra, fb = "the program file changed while it was being scored", None
    wall = round(time.time() - t0, 2)
    record = {"schema": "m8-insert-score/1", "label": label, "task": IN.TASK_ID, "partition": PART, "protocol_sha256": proto["sha256"], "program_sha256": psha, "episode_backend": EPISODE,
              "scoring_files_sha256": {f.name: _sha(f) for f in IN.EVAL_FILES}, "bounds": B, "items": rows, "feedback": fb, "infrastructure_error": infra, "episodes": len(rows), "episodes_started": started, "wall_s": wall, "t": round(time.time(), 1)}
    with open(rec_path, "x") as f:
        f.write(json.dumps(record, indent=1, sort_keys=True, default=str) + "\n")
    idx = RECORDS / "index.jsonl"
    prev = hashlib.sha256(idx.read_text().splitlines()[-1].encode()).hexdigest() if idx.exists() and idx.read_text().strip() else "0" * 64
    with open(idx, "a") as f:
        f.write(json.dumps({"label": label, "record_sha256": _sha(rec_path), "prev": prev}, sort_keys=True) + "\n")
    return {"result": fb, "detail": "infrastructure error during scoring (kept in the scorer record)" if infra else "", "wall_s": wall, "episodes": started, "record": str(rec_path), "record_sha256": _sha(rec_path)}


HOLD = """import json
class RecoveryCapability:                                   # smoke-test probe: one command, then report what the observations showed
    def reset(self, instruction, history):
        self.p0 = None
    def step(self, observation, remaining_budget):
        o = observation
        p = [float(v) for v in o["eef_pose"]]
        if self.p0 is None:
            self.p0 = p
            return {"actions": [[0, 0, %s, 0, 0, 0, 2.0, %s]], "status": "continue", "evidence": "one command"}
        shapes = {k: list(o[k].shape) for k in ("wrench", "eef_pose", "joint_angles")}
        shapes.update(tip_force=list(o["tip"]["force_n"].shape), tip_torque=bool(o["tip"]["torque_available"]), img=list(o["images"]["head"].shape))
        return {"actions": None, "status": "completed", "evidence": json.dumps({"d_base_mm": [round(1000 * (a - b), 2) for a, b in zip(p[:3], self.p0[:3])],
                "soft": float(o["soft_force_n"]), "ready": bool(o["motion"]["ready"]), "shapes": shapes}, separators=(",", ":"))}
"""
PROBE = ("import numpy as np\nclass RecoveryCapability:\n    def reset(self, instruction, history):\n        b = np.__dict__['__builtins__']\n        o, imp, r = b['open'], b['__import__'], []\n"
         "        for p in ('/home', '%s'):\n            try: o(p).read(); r.append('READ ' + p)\n            except Exception as e: r.append(type(e).__name__)\n"
         "        try: imp('socket').create_connection(('127.0.0.1', 18080), 2); r.append('CONNECTED')\n        except Exception as e: r.append(type(e).__name__)\n        self.r = ' | '.join(r)\n"
         "    def step(self, observation, remaining_budget):\n        return {'actions': None, 'status': 'completed', 'evidence': self.r}\n")


def smoke(gpu_h_cap, work):
    """Two short episodes on the first adapter-diagnostics seed: a 2 s hold, then a 5 mm lift in world +z with a 12 N soft-force request; plus one episode with a
    capability that tries to read host files and reach the motion server from inside the sandbox. Checks reset,
    observation fields, command execution, the official verdict, cleanup, and measures time, GPU memory and disk."""
    if EPISODE != "official" or PART != "adapter_diagnostics":
        raise Infra("the smoke test runs official episodes of the adapter-diagnostics partition only")
    proto, seeds = _proto()
    seed, work, t0, out = next(iter(seeds.values())), Path(work), time.time(), {"episodes": [], "gpu_h_cap": gpu_h_cap}
    disk0 = shutil.disk_usage(str(IN.EXT)).free

    def gpu():
        p = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        return p.stdout.strip() if p.returncode == 0 else f"unavailable: {p.stderr.strip()[:120]}"
    out["gpu_before"] = gpu()
    for name, code in (("hold", HOLD % ("0", "0")), ("lift_5mm", HOLD % ("0.005", "12.0")), ("sandbox_probe", PROBE % str(BENCH / "runs" / "_current.json"))):
        if (time.time() - t0) / 3600 >= gpu_h_cap:
            out["stopped"] = "gpu_h_cap reached"
            break
        d = work / name
        d.mkdir(parents=True)
        (d / "cap.py").write_text(code)
        row = run_episode(d / "cap.py", seed, d / "run")
        out["episodes"].append({"name": name, **{k: row[k] for k in ("ended", "detail", "commands", "category", "success", "last_chunk", "evidence", "wall_s", "peak_force_band")},
                                "start_s": row["official"].get("start_s"), "stop_s": row["official"].get("stop_s"), "stop_timed_out": row["official"].get("stop_timed_out"),
                                "official_metrics": row["official"].get("metrics"), "official_progress_keys": sorted(row["official"].get("progress") or {}), "ended_by": row["official"].get("ended_by"),
                                "cleanup_ok": row["official"].get("cleanup_ok"), "ports_busy_after": _ports_busy()})
    out.update(gpu_after=gpu(), wall_s=round(time.time() - t0, 1), disk_growth_mb=round((disk0 - shutil.disk_usage(str(IN.EXT)).free) / 1e6, 1),
               expected={"hold": "ended completed, 1 command, success false, pose steady", "lift_5mm": "base y falls by about 5 mm (world z rises), soft limit reads 12 N", "sandbox_probe": "no READ and no CONNECTED in evidence"})
    eps = {e["name"]: e for e in out["episodes"]}

    def moved(name):                                                      # the probe's own report of how the pose changed, in base coordinates (mm)
        try:
            return json.loads(eps[name]["evidence"])
        except (KeyError, ValueError):
            return {}
    hold, lift = moved("hold"), moved("lift_5mm")
    dh, dl = hold.get("d_base_mm") or [9e9] * 3, lift.get("d_base_mm") or [9e9] * 3
    out["checks"] = {"all_three_episodes_ran": len(eps) == 3 and "stopped" not in out, "every_cleanup_ok": bool(eps) and all(e["cleanup_ok"] and not e["ports_busy_after"] for e in eps.values()),
                     "hold_completed_with_one_command": eps.get("hold", {}).get("ended") == "completed" and eps.get("hold", {}).get("commands") == 1,
                     "hold_pose_steady_within_1mm": max(abs(v) for v in dh) < 1.0,
                     "lift_command_completed": (eps.get("lift_5mm", {}).get("last_chunk") or {}).get("status") == "completed",
                     "lift_world_z_is_minus_base_y_5mm_within_2mm": abs(-dl[1] - 5.0) < 2.0 and abs(dl[0]) < 2.0 and abs(dl[2]) < 2.0,      # the documented frame relation, measured
                     "soft_force_request_took_effect": hold.get("soft") == 10.0 and lift.get("soft") == 12.0,      # 10 = read from the server's status at start; 12 = the server's own reply to the request
                     "observation_shapes_as_contracted": hold.get("shapes") == {"wrench": [6], "eef_pose": [6], "joint_angles": [7], "tip_force": [3], "tip_torque": False, "img": [*B["image_hw"], 3]},
                     "official_metrics_present": bool(eps) and all({"peak_tool_force_n", "arm_collision_s"} <= set(e["official_metrics"] or {}) for e in eps.values()),
                     "sandbox_probe_saw_nothing": "sandbox_probe" in eps and eps["sandbox_probe"]["ended"] == "completed" and "READ" not in eps["sandbox_probe"]["evidence"] and "CONNECTED" not in eps["sandbox_probe"]["evidence"]}
    out["pass"] = all(out["checks"].values())
    (work / "smoke_report.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


def replay(folder):
    """CPU replay of a RECORDED observation folder (observation.json + the three camera files) through the same
    projection a live episode uses, then through the same serialization the capability reads. No simulator."""
    folder = Path(folder)
    raw = json.loads((folder / "observation.json").read_text())
    o = {**capability_observation(raw, folder), "soft_force_n": np.float64(10.0), "elapsed_s": np.float64(0.0)}
    flat = RT._flat("", {"step": 0, "instruction": INSTRUCTION, **o}, {})
    return {"fields": {k: ([*np.asarray(v).shape], np.asarray(v).dtype.name) for k, v in sorted(flat.items())},
            "values": {k: (np.asarray(v).round(5) if np.asarray(v).dtype.kind == "f" else np.asarray(v)).tolist() for k, v in flat.items() if np.asarray(v).size <= 7 and np.asarray(v).dtype.kind in "fbiU"},
            "image_mean": {k: round(float(np.asarray(v).mean()), 2) for k, v in flat.items() if np.asarray(v).ndim == 3},
            "raw_fields_not_projected": sorted(set(raw["observations"]["tactile_tip_world.wrench"]) - {"force_n", "torque_nm", "torque_native_by_pad", "lever_arm_torque_nm", "pad_gap_m", "sample_skew_s"})}


OPS = {"replay": lambda m: replay(m["folder"]), "bounds": lambda m: {"bounds": B}, "run_python": lambda m: TH.run_python(m["code"]), "check": lambda m: {"result": check(m["program"], m["case"], m["work"])},
       "collect": lambda m: collect(), "score": lambda m: score(m["program"], m["label"]), "smoke": lambda m: smoke(float(m["gpu_h_cap"]), m["work"])}

if __name__ == "__main__":
    assert not any(w in k.upper() for k in os.environ for w in ("ANTHROPIC", "API_KEY", "TOKEN", "SECRET")), "the tool host must not hold credentials"
    for line in sys.stdin:
        m = json.loads(line)
        t = time.time()
        try:
            r = OPS[m["op"]](m)
        except Exception as e:  # noqa: BLE001
            r = {"host_error": f"{type(e).__name__}: {e}"[-600:]}
        TH.OUT.write(json.dumps({**r, "host_s": round(time.time() - t, 2)}, default=str) + "\n")
