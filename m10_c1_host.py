#!/usr/bin/env python3
"""SCALE001-M10 C1 deployable episode host (policy environment). Started ONLY by m10_c1.py (C1Host) with an allowlisted
environment and never a credential. Used for the C1 experience collection, the nominal qualification and the matched
evaluation (plan section 12.20). PREPARED, NOT RUN ON THE SIMULATOR.

This is the frozen insertion host and the M9 trace recorder, both imported and NOT changed (scoring, chunk validation,
the motion-server path and the verdict are theirs). Unlike the D0 diagnostic host it reads NO simulator state during an
episode: there is no oracle proxy, no simulator RPC and no credential read, and nothing is added to an observation. An
episode's records are therefore of deployable provenance (m10_record.DEPLOYABLE, tier V). Additions inside the episode:

  C1Recorder     the M9 recorder plus up to EVENT_KEYFRAMES extra keyframes at the observations where the controller's
                 evidence reports a new phase (as the D0 host's EventRecorder).
  SafetyProxy    around the frozen episode:
    start          refused (Infra, before the simulator starts) while the stage halt file exists or an earlier episode of
                   this host failed its checks, or when storage (stage cap, project ceiling, disk margin) cannot take the
                   next episode at its hard bound.
    execute        BEFORE each chunk: a row whose soft force exceeds the configured C1 cap (soft_force_cap_n; 18 N, the
                   baseline's highest request, below the frozen validator's 25 N) is refused and the chunk is not sent (a
                   boundary violation: the episode ends as motion_stopped and the stage halts). Then the benchmark run's own motion_server.log is read (trusted side only; never given to
                   the controller) for a protective stop since the previous chunk (the idle guard stops motion and
                   silently re-anchors the reference). If there is one, the chunk is NOT sent: the frozen loop receives
                   {"status": "failed", "reason": "protective stop"} and ends the episode as motion_stopped. No episode
                   resumes after a protective stop. Turn 20 E: the check is repeated before EVERY row of a chunk (the
                   proxy hands the frozen executor one row at a time; the executor already sent rows one by one, so
                   the commands and their order are unchanged), and before every host unloading row.
                   S1 (m10_c1_supervise, user turn 17): from the observations the controller receives (the proxy only
                   reads them), a sustained stall - tool force >= 16 N for 12 s or >= 8 N for 45 s with < 0.2 mm of
                   motion - refuses the next chunk with "host stall termination"; the frozen loop ends the episode as
                   motion_stopped. A host stall termination is an intervention, not an integrity failure.
    stop           T (user turn 20 E): before the stop command the host takes one observation in EVERY episode (a
                   measurement only; no motion follows it unless S2 applies). Without an official insertion, a terminal
                   force above 6 N, or one that could not be measured, is a safety failure - whatever the controller
                   claimed (m10_c1_supervise.residual_failure).
                   S2 (user turn 17): if the controller did not report completed, no protective
                   stop occurred, the last chunk sent was completed (or refused by the host), and the observation
                   shows a ready, homed, unfaulted impedance state, a residual force above 6 N is relieved by lifting in
                   validated rows at 10 mm/s (2 mm probe, then sized by the measured stiffness; at most 60 mm, 10 rows,
                   40 s), re-observing after each. Turn 20: protective stops are rechecked before every row, a row is
                   sent only if it can finish inside the 40 s, and unloading stops when a row made the load worse. An
                   unrelieved residual force above 6 N is a safety failure. Host motion is logged in the episode log
                   (host_supervision).
    stop / abort   guard events are snapshotted BEFORE the stop command (events after it come from the servers' shutdown
                   and are logged as teardown_guard_events, never counted or exported); after the official verdict: the safety checks (frozen D0 thresholds: peak tool force >= 30 N, a chunk
                   the motion server did not complete, a protective stop, missing or non-finite evidence, the episode
                   deadline) -> any failure is written to the stage halt file and no later episode starts. Every failure
                   is classed "safety" (force, motion stop, protective stop) or "infrastructure" (everything else).
                   The sanitized motion events of the episode (m10_experience.sanitize_motion) and the integrity result
                   go to the trusted episode log trusted/episodes/<label>/<item>.json (never the trace directory).
  refusals       (config_violations) a protocol whose m10_role is not "c1_deployable", a partition the stage does not
                 name, a program whose sha256 is not the configured baseline or candidate, an episode log inside the
                 evidence or trace directory, a missing storage cap or halt file, a threshold override outside the fake
                 backend, and every op other than score / bounds.

M10_C1_CONFIG (JSON, from the trusted runner): partition, program_sha256, soft_force_cap_n, episode_log_dir, halt_file, storage {cap_bytes,
root, prior_run_dirs, episode_worst_bytes, record_reserve_bytes, after_bytes}, project {...} (official episodes),
integrity_override (fake backend only)."""
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import m10_c1_supervise as SV
import m9_trace_host as T

HOST = T.HOST
IN = HOST.IN
CFG = json.loads(os.environ.get("M10_C1_CONFIG", "{}"))
ROLE = "c1_deployable"
EVENT_KEYFRAMES = 4
THRESHOLDS = {"peak_force_n": 30.0, "deadline_slack_s": 60.0}              # = m10_oracle.INTEGRITY (frozen plan values); oracle-only checks have no C1 equivalent
SAFETY_MARKS = ("peak tool force", "motion server stopped", "protective stop", "boundary", "residual load", "host unloading")
HALT, STARTED, RUN_DIRS = [], [], []
# motion_server.log lines (the benchmark's own log; same patterns as m10_d0.motion_guard_events)
JOB_LINE = re.compile(r"^\S+ (\S+) INFO Job \S+: action 1/\d+ \(delta\)")
GUARD_LINE = re.compile(r"^\S+ (\S+) WARNING (?:Idle protection stopped motion: (.+?)\. Communication|Job \S+ aborted: (.*))")


def _bytes(paths):
    return sum(f.stat().st_size for p in map(Path, paths) if p.exists() for f in ([p] if p.is_file() else p.rglob("*")) if f.is_file() and not f.is_symlink())


def stage_bytes(s):
    dirs = [*s.get("prior_run_dirs", []), *RUN_DIRS]
    return _bytes([s["root"], *[x for d in dirs for x in (str(d), str(Path(d).parent / "_aborted" / Path(d).name))]])


def storage_refusal(s, finished):
    used = stage_bytes(s)
    need = int(s["episode_worst_bytes"]) + (finished + int(s.get("prior_episodes", 0))) * int(s["record_reserve_bytes"]) + int(s.get("after_bytes", 0))
    if used + need > int(s["cap_bytes"]):
        return f"storage guard: {used} B used + {need} B (next episode worst case, record reserve, stage files) > {int(s['cap_bytes'])} B authorized cap"
    return None


def project_refusal(pr, s):
    if not pr:
        return None
    grown = stage_bytes(s) - int(pr["stage_bytes_at_start"])
    need = int(s["episode_worst_bytes"]) + int(pr["peak_bytes"])
    if int(pr["footprint_bytes_at_start"]) + grown + need > int(pr["ceiling_bytes"]):
        return f"project guard: footprint {int(pr['footprint_bytes_at_start']) + grown} B + {need} B > {int(pr['ceiling_bytes'])} B project ceiling"
    if shutil.disk_usage(str(pr["disk_path"])).free - need < int(pr["free_margin_bytes"]):
        return "project guard: physical disk margin"
    return None


def classify(failures):
    return ["safety" if any(f.startswith(m) for m in SAFETY_MARKS) and "evidence" not in f else "infrastructure" for f in failures]


def _finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def guard_events(log_text):
    """Raw guard events of a motion_server.log, in order, with the number of delta jobs before each (trusted)."""
    jobs, ev = 0, []
    for ln in log_text.splitlines():
        if JOB_LINE.match(ln):
            jobs += 1
            continue
        m = GUARD_LINE.match(ln)
        if m:
            ev.append({"kind": "idle_stop" if m.group(2) else "job_aborted", "reason": (m.group(2) or m.group(3) or "")[:80], "after_commands": jobs})
    return jobs, ev


def protective(ev):
    """An idle-guard stop is a protective stop unless it is teardown (cancel at the end of the episode)."""
    return ev["kind"] == "idle_stop" and "cancel" not in ev["reason"].lower()


def integrity(official, last_chunk, episode_s, protective_stops, limits=THRESHOLDS):
    bad = []
    if last_chunk and last_chunk.get("status") != "completed" and last_chunk.get("reason") != SV.HOST_STALL:      # S1 is an intervention, not a failure
        bad.append(f"motion server stopped a chunk: {str(last_chunk.get('reason'))[:60]}")
    if protective_stops:
        bad.append(f"protective stop: {len(protective_stops)} idle-guard stop(s) during the episode")
    peak = ((official or {}).get("metrics") or {}).get("peak_tool_force_n")
    if official is not None and not _finite(peak):
        bad.append("peak tool force evidence missing or non-finite")
    elif official is not None and float(peak) >= limits["peak_force_n"]:
        bad.append(f"peak tool force {float(peak):.1f} N >= {limits['peak_force_n']} N")
    if not _finite(episode_s):
        bad.append("episode time missing or non-finite")
    elif episode_s > HOST.B["episode_wall_s"] + limits["deadline_slack_s"]:
        bad.append(f"episode took {episode_s:.0f} s, beyond the {HOST.B['episode_wall_s']} s deadline + {limits['deadline_slack_s']} s")
    return bad


def config_violations(cfg, proto, partition, evidence, traces):
    bad = []
    if proto.get("m10_role") != ROLE:
        bad.append("the protocol is not an M10 C1 deployable protocol")
    if partition != cfg.get("partition"):
        bad.append(f"partition {partition!r} is not the one this stage names")
    if not isinstance(cfg.get("program_sha256"), str) or len(cfg["program_sha256"]) != 64:
        bad.append("no configured program sha256")
    el = Path(str(cfg.get("episode_log_dir") or "/nonexistent")).resolve()
    for p in (Path(evidence).resolve(), Path(traces).resolve()):
        if el == p or p in el.parents or el in p.parents:
            bad.append("the episode log must not share a path with the evidence or trace directory")
    s = cfg.get("storage") or {}
    if not all(isinstance(s.get(k), int) and s[k] > 0 for k in ("cap_bytes", "episode_worst_bytes", "record_reserve_bytes")) or not s.get("root"):
        bad.append("no storage cap")
    if not cfg.get("halt_file"):
        bad.append("no stage halt file")
    if not isinstance(cfg.get("soft_force_cap_n"), (int, float)) or not 0 < float(cfg["soft_force_cap_n"]) <= 18.0:
        bad.append("no C1 soft-force cap (at most 18 N)")
    pr = cfg.get("project") or {}
    if HOST.EPISODE != "fake" and not (all(isinstance(pr.get(k), int) for k in ("footprint_bytes_at_start", "stage_bytes_at_start", "ceiling_bytes", "peak_bytes", "free_margin_bytes"))
                                       and pr.get("disk_path")):
        bad.append("no project storage guard")
    if cfg.get("integrity_override") and HOST.EPISODE != "fake":
        bad.append("integrity thresholds are fixed for official episodes")
    return bad


class SafetyProxy:
    """Around one episode of the frozen host, inside the recorder. Reads no simulator state; adds nothing to any
    observation; may only refuse to start, refuse to send a chunk after a protective stop, and halt the stage."""

    def __init__(self, ep, cfg):
        self._ep, self._cfg, self._item, self._label, self._seen = ep, cfg, None, None, 0

    def __getattr__(self, name):
        return getattr(self._ep, name)

    def start(self, seed, work):
        hf = Path(self._cfg["halt_file"])
        if HALT or hf.exists():
            raise HOST.Infra("C1 safety stop after a previous episode of this stage: " + ("; ".join(HALT) or hf.read_text()[:300]))
        why = storage_refusal(self._cfg["storage"], len(STARTED)) or project_refusal(self._cfg.get("project"), self._cfg["storage"])
        if why:
            raise HOST.Infra(why)
        w = Path(work).resolve()
        self._label, self._item, self._t0, self._seen, self._stops, self._refused = w.parent.name, w.name, time.time(), 0, [], []
        self._pre_stop_events = None
        self._hist, self._decision, self._host_refused, self._stall, self._unload = [], None, False, None, None
        STARTED.append(self._item)
        try:
            return self._ep.start(seed, work)
        finally:
            if getattr(self._ep, "run", None):
                RUN_DIRS.append(str(self._ep.run))

    def _log(self):
        f = Path(str(getattr(self._ep, "run", "") or "/nonexistent")) / "motion_server.log"
        return f.read_text(errors="replace") if f.is_file() else ""

    def _new_protective_stops(self):
        _, ev = guard_events(self._log())
        new = [e for e in ev[self._seen:] if protective(e)]
        self._seen = len(ev)
        self._stops += new
        return new

    def observe(self):
        o = self._ep.observe()                                            # passed on unchanged; the host keeps (t, |F|, pose) for S1
        smp = SV.sample(o)
        if smp is not None:
            self._hist.append(smp)
        return o

    def note_decision(self, status):
        self._decision = status

    def execute(self, rows):
        cap = self._cfg.get("soft_force_cap_n")
        over = [float(r[7]) for r in rows if cap is not None and float(r[7]) > float(cap)]
        if over:                                                          # refused before anything reaches the motion server
            self._refused.append(max(over))
            self._host_refused = True                                     # the last chunk the server ran was completed: the reference is known
            self._ep.last = {"status": "failed", "reason": "command refused: soft force above the C1 cap"}
            return self._ep.last
        st = SV.stall(self._hist)
        if st:                                                            # S1: the chunk is not sent; the frozen loop ends the episode
            self._stall, self._host_refused = st, True
            self._ep.last = {"status": "failed", "reason": SV.HOST_STALL}
            return self._ep.last
        if not rows:
            return self._ep.execute(rows)
        for r in rows:                                                    # the frozen executor sends the rows one by one; the proxy hands them over one by one
            if self._new_protective_stops():                              # rechecked before EVERY row: a stopped episode never resumes
                self._ep.last = {"status": "failed", "reason": "protective stop"}
                return self._ep.last
            res = self._ep.execute([r])                                   # same commands, same order as execute(rows): it returns at the first row not completed
            if res.get("status") != "completed":
                return res
        return res

    def _safe_unload(self):
        """T and S2. Returns the host_supervision unload record. The observation is taken in every episode; motion is sent
        only when the gate allows it, and only through the frozen validator."""
        u = SV.UNLOAD
        gate = SV.unload_gate(self._decision, self._stops, getattr(self._ep, "last", None), self._host_refused)
        try:
            o = self._ep.observe()
        except Exception as e:  # noqa: BLE001
            return {"performed": False, "why": gate or f"no fresh observation ({type(e).__name__})", "force_n": None, "measured": False,
                    **({"measurement_only": True} if gate else {"unsafe_residual_unknown": True})}
        smp = SV.sample(o)
        f0 = smp[1] if smp else None
        if gate:                                                          # measurement only: no motion after a completed claim, a protective stop or an incomplete chunk
            return {"performed": False, "why": gate, "force_n": None if f0 is None else round(f0, 2), "measured": f0 is not None, "measurement_only": True}
        why = SV.motion_state_refusal(o)
        if why:
            return {"performed": False, "why": why, "force_n": f0, "measured": f0 is not None, **({} if f0 is not None else {"unsafe_residual_unknown": True})}
        if f0 <= u["target_n"]:
            return {"performed": False, "why": "force at or below the unloading target", "force_n": round(f0, 2), "measured": True}
        t0, rows, f, k, lifted = time.time(), 0, f0, u["k_n_m"], 0.0
        rec = {"performed": True, "force_before_n": round(f0, 2), "rows": 0}
        while rows < u["max_rows"]:
            step = SV.unload_step(f, k, lifted, rows == 0)
            if step <= 0:
                rec.update(why="lift limit reached")
                break
            row = SV.unload_row(step)
            left = u["max_s"] - (time.time() - t0)
            bad = IN.validate_chunk([row], 1, left) if left > 0 else ["no time left"]
            if bad:                                                       # includes a row that could not finish inside the unloading deadline
                rec.update(why=("unloading deadline: " if left < row[6] else "validator refused the unload row: ") + bad[0][:80])
                break
            if self._new_protective_stops():                              # rechecked at every dispatch boundary
                rec.update(why="protective stop before an unload row")
                break
            res = self._ep.execute([row])
            rows += 1
            if res.get("status") != "completed":
                rec.update(why="an unload row was not completed by the motion server")
                break
            if self._new_protective_stops():
                rec.update(why="protective stop during unloading")
                break
            try:
                o = self._ep.observe()
            except Exception as e:  # noqa: BLE001
                rec.update(why=f"no observation during unloading ({type(e).__name__})")
                break
            if SV.motion_state_refusal(o):
                rec.update(why="unsafe motion state during unloading: " + SV.motion_state_refusal(o))
                break
            f_new = SV.sample(o)[1]
            lifted += step
            if SV.worse(f, f_new):
                f = f_new
                rec.update(why="the load rose during unloading")
                break
            k, f = SV.stiffness(f, f_new, step, k), f_new
            if f <= u["target_n"]:
                break
            if time.time() - t0 >= u["max_s"]:
                rec.update(why="unloading deadline")
                break
        rec.update(rows=rows, lifted_mm=round(lifted * 1e3, 2), force_after_n=round(f, 2), relieved=f <= u["target_n"], s=round(time.time() - t0, 2))
        return rec

    def _save(self, end, official):
        bad = ["episode aborted by an infrastructure fault"] if end == "abort" else []
        try:
            if end != "stop":                                             # stop() already took the snapshot before the stop command
                self._new_protective_stops()
            jobs, ev = guard_events(self._log())
            pre = self.__dict__.get("_pre_stop_events")
            n = len(ev) if end != "stop" or pre is None else pre            # no snapshot: every event counts (fail closed)
            ev, teardown = ev[:n], ev[n:]                                   # after the stop command the servers shut down: logged, never counted
            bad += integrity(official, getattr(self._ep, "last", None), time.time() - self._t0, self._stops, {**THRESHOLDS, **(self._cfg.get("integrity_override") or {})})
            if end == "stop":                                              # T: the official verdict decides, never the controller's claim
                why = SV.residual_failure(self.__dict__.get("_unload"), isinstance(official, dict) and official.get("success") is True)
                if why:
                    bad.append(why)
            if self._refused:
                bad.append(f"boundary: a chunk requesting {max(self._refused):.1f} N soft force (cap {self._cfg.get('soft_force_cap_n')} N) was refused before execution")
        except Exception as e:  # noqa: BLE001
            jobs, ev, teardown = None, [], []
            bad.append(f"integrity check error ({type(e).__name__})")
        s = self._cfg["storage"]
        try:
            if stage_bytes(s) + len(STARTED) * int(s["record_reserve_bytes"]) + int(s.get("after_bytes", 0)) > int(s["cap_bytes"]):
                bad.append("storage: the stage total after this episode leaves no room for the records within the authorized cap")
        except Exception as e:  # noqa: BLE001
            bad.append(f"storage finalization check error ({type(e).__name__})")
        HALT.extend(bad)
        try:
            d = Path(self._cfg["episode_log_dir"]) / str(self._label)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{self._item}.json").write_text(json.dumps({"schema": "m10-c1-episode-log/1", "provenance": "deployable", "item": self._item, "end": end,
                                                              "integrity": {"failures": bad, "classes": classify(bad), "thresholds": {**THRESHOLDS, **(self._cfg.get("integrity_override") or {})}},
                                                              "motion_log": {"delta_jobs": jobs, "guard_events": ev, "protective_stops_during_episode": len(self._stops),
                                                                             "teardown_guard_events": teardown},
                                                              "host_supervision": {"supervise_version": SV.VERSION, "stall_termination": self.__dict__.get("_stall"),
                                                                                   "unload": self.__dict__.get("_unload"), "decision_status": self.__dict__.get("_decision"),
                                                                                   "observations_seen": len(self.__dict__.get("_hist") or [])},
                                                              "episode_s": round(time.time() - self._t0, 2)}, default=str) + "\n")
        except Exception:  # noqa: BLE001
            HALT.append("episode log not written")
        if HALT:
            try:
                hf = Path(self._cfg["halt_file"])
                hf.parent.mkdir(parents=True, exist_ok=True)
                with open(hf, "a") as f:
                    f.write(json.dumps({"item": self._item, "label": self._label, "failures": list(HALT), "classes": classify(list(HALT)), "t": round(time.time(), 1)}) + "\n")
            except Exception:  # noqa: BLE001
                pass

    def stop(self):
        off = None
        try:
            self._new_protective_stops()                                  # every guard event up to the stop command counts
            try:
                self._unload = self._safe_unload()                        # S2, before the stop command (its guard events count)
            except Exception as e:  # noqa: BLE001
                self._unload = {"performed": False, "why": f"host unloading error ({type(e).__name__})", "error": True}
            self._new_protective_stops()
            self._pre_stop_events = len(guard_events(self._log())[1])
            off = self._ep.stop()
            return off
        finally:
            self._save("stop", off)

    def abort(self):
        try:
            return self._ep.abort()
        finally:
            self._save("abort", None)


class C1Recorder(T.Recorder):
    """The M9 recorder; a phase change reported in the evidence keeps that observation's images as a keyframe."""

    def keep_decision(self, out):
        super().keep_decision(out)
        res = out[0] if isinstance(out, (list, tuple)) and out else None
        try:                                                              # the controller's own status, for S2 (a proxy fault must never reach the episode)
            self._ep.note_decision(str(res.get("status")) if isinstance(res, dict) else None)
        except Exception:  # noqa: BLE001
            pass
        m = re.search(r" ph=(P\d)", self._dec[-1]["evidence"])
        ph, prev = (m.group(1) if m else None), self.__dict__.get("_ph")
        if ph and ph != prev:
            ev = self.__dict__.setdefault("_events", [])
            if prev is not None and len(ev) < EVENT_KEYFRAMES and self._last is not None:
                self._frames.setdefault(self._last[0], self._last[1])
                ev.append(self._last[0])
            self._ph = ph


def episode():
    return C1Recorder(SafetyProxy(T._episode(), CFG))


def checked_score(m, bad):
    if bad:
        return {"host_error": "refused: " + "; ".join(bad)}
    import hashlib
    if hashlib.sha256(Path(m["program"]).read_bytes()).hexdigest() != CFG["program_sha256"]:
        return {"host_error": "refused: the program is not the one this C1 host was configured for"}
    return HOST.score(m["program"], m["label"])


def ops(bad):
    return {"score": lambda m: checked_score(m, bad), "bounds": lambda m: {"bounds": HOST.B}}


if __name__ == "__main__":
    assert not any(w in k.upper() for k in os.environ for w in ("ANTHROPIC", "API_KEY", "TOKEN", "SECRET")), "the tool host must not hold credentials"
    try:
        BAD = config_violations(CFG, IN.protocol(os.environ["M8_INSERT_PROTOCOL"]), HOST.PART, HOST.EVIDENCE, T.TRACES)
    except Exception as e:  # noqa: BLE001
        BAD = [f"configuration unreadable ({type(e).__name__})"]
    if not BAD:
        HOST._episode, HOST._cell = episode, T.cell
    OPS = ops(BAD)
    for line in sys.stdin:
        m = json.loads(line)
        t = time.time()
        try:
            r = OPS[m["op"]](m) if m.get("op") in OPS else {"host_error": f"refused: op {m.get('op')!r} is not served by the C1 host"}
        except Exception as e:  # noqa: BLE001
            r = {"host_error": f"{type(e).__name__}: {e}"[-600:]}
        HOST.TH.OUT.write(json.dumps({**r, "host_s": round(time.time() - t, 2)}, default=str) + "\n")
