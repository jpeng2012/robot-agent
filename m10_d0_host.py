#!/usr/bin/env python3
"""SCALE001-M10 D0 trusted diagnostic host (policy environment). Started ONLY by m10_d0.py (D0Host), with an allowlisted
environment and never a credential. Never given to a coding agent; an F2 / deployable run never uses it.

This is the frozen insertion host and the M9 trace recorder, both imported and NOT changed (scoring, validation of every
chunk, the motion server path and the verdict are theirs), with three additions inside its episode object:

  OracleProxy     after each observation the truth is read (m10_oracle_client.py, a separate process given the
                  episode's simulator credential on stdin) and written to the trusted oracle log. Tier T1 adds observation["oracle"]
                  (m10_oracle.deliver, with the pre-registered D1 offset of this item, if any); tier VD0 adds nothing.
  EventRecorder   the M9 recorder, plus up to EVENT_KEYFRAMES extra keyframes at the observations where the
                  controller's evidence reports a new phase. The trace keeps only the recorder's allowlisted fields:
                  the oracle never enters it.
  refusals        (config_violations) a protocol whose m10_role is not "d0_oracle_diagnostic", a partition other than
                  the two D0 ones, a program whose sha256 is not the one the tier requires (T1: m10_oracle.
                  diagnostic_program(); VD0: insert_f2.py unchanged), D1 offsets outside T1, an oracle log inside the
                  evidence or trace directory, a missing storage cap, a threshold override outside the fake backend,
                  and every op other than score / bounds.
  integrity stop  (integrity) after EVERY episode, the first included: oracle client faults, frame check, oracle/robot
                  TCP displacement agreement, oracle delivery by tier, motion-server stop, peak tool force, oracle
                  overhead, episode deadline. Any failure -> no further episode: the next start raises Infra BEFORE
                  the simulator is started, and the frozen score loop records it and stops.
  storage guard   (storage_refusal) before every episode: the run directory and the benchmark run folders of this
                  run are measured on disk; refused (Infra, before the simulator starts) unless used + the next
                  episode's worst case + the record reserve of the finished episodes fits the authorized cap.

m10_d0_host/2 (plan amendment 3, 2026-12-08; Codex and Neon audits of cf28745):
  stage halt      an integrity failure is also written to the stage's halt file (cfg halt_file); every start in this
                  stage - in this host or in a later host of the same stage (next D1 cell) - refuses while it exists.
  evidence        a missing or non-finite official peak force or episode time is an integrity failure; every failure
                  is classed "safety" (peak force, motion stop) or "infrastructure" (everything else). Both stop.
  frame guard     synchronized: the simulator TCP is read just before and just after each observation; the eef_pose
                  vs simulator displacement check (2 mm, unchanged) uses only observations where the simulator TCP
                  did not move across that bracket, so both sides describe the same state. Fewer than 2 such
                  observations in an official episode is an infrastructure failure (unverifiable), not a pass.
  in-hand truth   the oracle reads the hand body frame in the same locked call as the peg (atomic peg-in-hand).
  storage         the per-episode reservation is the stage's hard per-episode bound (runner), aborted run folders
                  are counted, the project ceiling and the physical disk margin are checked before every start,
                  and after every episode the stage total is re-measured (finalization check).
  deadline        oracle reads are bounded by the episode deadline (frozen wall + slack); past it the episode is
                  aborted through the frozen host's own abort path.

M10_D0_CONFIG (JSON, from the trusted runner): tier, program_sha256, oracle_dir, inject {item: {e_m, tilt_deg, azimuth_deg}},
storage {cap_bytes, root, prior_run_dirs, episode_worst_bytes, record_reserve_bytes}, halt_file (stage halt file),
project {footprint_bytes_at_start, stage_bytes_at_start, ceiling_bytes, peak_bytes, free_margin_bytes, disk_path} (official
episodes), integrity_override (fake backend only)."""
import json
import math
import shutil
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import m9_trace_host as T

import m10_oracle as O

HOST = T.HOST
IN = HOST.IN
np = HOST.np
CFG = json.loads(os.environ.get("M10_D0_CONFIG", "{}"))
ROLE = "d0_oracle_diagnostic"
D0_PARTITIONS = ("adapter_diagnostics", "acquisition_practice")
EVENT_KEYFRAMES = 4
CLIENT = Path(__file__).resolve().with_name("m10_oracle_client.py")
INTEGRITY = O.INTEGRITY
HALT, STARTED, RUN_DIRS = [], [], []                                      # this host process: integrity failures; episodes started; their benchmark run folders


SAFETY_MARKS = ("peak tool force", "motion server stopped")               # a measured excursion; missing or non-finite evidence is infrastructure


def _bytes(paths):
    return sum(f.stat().st_size for p in map(Path, paths) if p.exists() for f in ([p] if p.is_file() else p.rglob("*")) if f.is_file() and not f.is_symlink())


def _with_aborted(dirs):
    """A run folder and where the frozen host's abort moves it (runs/_aborted/<name>)."""
    return [x for d in dirs for x in (str(d), str(Path(d).parent / "_aborted" / Path(d).name))]


def stage_bytes(s):
    return _bytes([s["root"], *_with_aborted([*s.get("prior_run_dirs", []), *RUN_DIRS])])


def storage_refusal(s, finished):
    used = stage_bytes(s)
    need = int(s["episode_worst_bytes"]) + (finished + int(s.get("prior_episodes", 0))) * int(s["record_reserve_bytes"]) + int(s.get("after_bytes", 0))
    if used + need > int(s["cap_bytes"]):
        return f"storage guard: {used} B used + {need} B (next episode worst case, record reserve, stage files) > {int(s['cap_bytes'])} B authorized cap"
    return None


def project_refusal(pr, s):
    """Project ceiling and physical disk margin before a start: the project footprint measured at the stage start plus
    what this stage has written since, plus the next episode's reservation and the frozen peak allowance."""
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


def integrity(rows, tier, official, last_chunk, episode_s, limits=INTEGRITY, require_sync=True):
    """Why this episode fails the D0 integrity and safety checks (empty = passes). From the trusted log and the verdict.
    require_sync: official episodes must provide synchronized frame evidence (fake backend: no simulator TCP)."""
    bad = []
    if not rows:
        bad.append("no observation was logged")
    if any(r.get("oracle_fault") for r in rows):
        bad.append("oracle client fault: " + next(r["oracle_fault"] for r in rows if r.get("oracle_fault"))[:80])
    if any(r.get("frame_check") is False for r in rows):
        bad.append("oracle/robot frame check failed")
    tc = [(r["tcp"], r["sim_tcp_world"]) for r in rows if r.get("tcp") is not None and _vec3(r.get("sim_tcp_world")) and _vec3(r.get("sim_tcp_before"))
          and math.dist(r["sim_tcp_world"], r["sim_tcp_before"]) <= limits["rest_tcp_m"]]       # synchronized: the simulator TCP did not move across the observation
    if len(tc) >= 2:
        dev = max(math.dist([a - b for a, b in zip(t, tc[0][0])], [a - b for a, b in zip(s, tc[0][1])]) for t, s in tc)
        if dev > limits["tcp_displacement_m"]:
            bad.append(f"TCP displacement disagrees between eef_pose and the simulator by {dev * 1e3:.2f} mm (at rest)")
    elif require_sync and rows:
        bad.append(f"frame consistency unverifiable: {len(tc)} observations at rest with simulator TCP before and after")
    if tier == "T1" and rows and not all(r.get("delivered_to_controller") for r in rows):
        bad.append("T1: the oracle was not delivered at every observation")
    if tier != "T1" and any(r.get("delivered_to_controller") for r in rows):
        bad.append("the oracle was delivered outside T1")
    if last_chunk and last_chunk.get("status") != "completed":
        bad.append(f"motion server stopped a chunk: {str(last_chunk.get('reason'))[:60]}")
    peak = ((official or {}).get("metrics") or {}).get("peak_tool_force_n")
    if official is not None and not _finite(peak):
        bad.append("peak tool force evidence missing or non-finite")
    elif official is not None and float(peak) >= limits["peak_force_n"]:
        bad.append(f"peak tool force {float(peak):.1f} N >= {limits['peak_force_n']} N")
    if any(not _finite(r.get("oracle_s")) or float(r["oracle_s"]) > limits["oracle_s_max"] for r in rows):
        bad.append(f"oracle overhead above {limits['oracle_s_max']} s (or not recorded) at one observation")
    if not _finite(episode_s):
        bad.append("episode time missing or non-finite")
    elif episode_s > HOST.B["episode_wall_s"] + limits["deadline_slack_s"]:
        bad.append(f"episode took {episode_s:.0f} s, beyond the {HOST.B['episode_wall_s']} s deadline + {limits['deadline_slack_s']} s")
    return bad


def _vec3(v):
    return isinstance(v, list) and len(v) == 3 and all(_finite(x) for x in v)


def required_sha(tier):
    return O.sha(O.diagnostic_program()) if tier == "T1" else O.sha(O.deployable_source()) if tier == "VD0" else None


def config_violations(cfg, proto, partition, evidence, traces):
    bad = []
    if proto.get("m10_role") != ROLE:
        bad.append("the protocol is not an M10 D0 diagnostic protocol")
    if partition not in D0_PARTITIONS:
        bad.append(f"partition {partition!r} is not served by the D0 host")
    if cfg.get("tier") not in O.TIERS:
        bad.append("unknown tier")
    elif cfg.get("program_sha256") != required_sha(cfg["tier"]):
        bad.append("the configured program is not the one this tier requires")
    if cfg.get("inject") and cfg.get("tier") != "T1":
        bad.append("D1 offsets are only defined for T1")
    od = Path(str(cfg.get("oracle_dir") or "/nonexistent")).resolve()
    for p in (Path(evidence).resolve(), Path(traces).resolve()):
        if od == p or p in od.parents or od in p.parents:
            bad.append("the oracle log must not share a path with the evidence or trace directory")
    s = cfg.get("storage") or {}
    if not all(isinstance(s.get(k), int) and s[k] > 0 for k in ("cap_bytes", "episode_worst_bytes", "record_reserve_bytes")) or not s.get("root"):
        bad.append("no storage cap")
    if not cfg.get("halt_file"):
        bad.append("no stage halt file")
    pr = cfg.get("project") or {}
    if HOST.EPISODE != "fake" and not (all(isinstance(pr.get(k), int) for k in ("footprint_bytes_at_start", "stage_bytes_at_start", "ceiling_bytes", "peak_bytes", "free_margin_bytes"))
                                       and pr.get("disk_path")):
        bad.append("no project storage guard")
    if cfg.get("integrity_override") and HOST.EPISODE != "fake":
        bad.append("integrity thresholds are fixed for official episodes")
    return bad


class OracleProxy:
    """Around one episode of the frozen host, inside the recorder. Every call goes to the episode; the oracle is
    an addition to the returned observation (T1) and a trusted log row, nothing else."""

    def __init__(self, ep, cfg):
        self._ep, self._cfg, self._rows, self._item, self._label = ep, cfg, [], None, None

    def __getattr__(self, name):
        return getattr(self._ep, name)

    def start(self, seed, work):
        hf = Path(self._cfg["halt_file"])
        if HALT or hf.exists():                                           # raised before the simulator is started; the frozen score records it and stops
            raise HOST.Infra("D0 integrity stop after a previous episode of this stage: " + ("; ".join(HALT) or hf.read_text()[:300]))
        why = storage_refusal(self._cfg["storage"], len(STARTED)) or project_refusal(self._cfg.get("project"), self._cfg["storage"])
        if why:
            raise HOST.Infra(why)
        w = Path(work).resolve()
        self._label, self._item, self._rows, self._t0 = w.parent.name, w.name, [], time.time()
        self._deadline = self._t0 + HOST.B["episode_wall_s"] + float({**INTEGRITY, **(self._cfg.get("integrity_override") or {})}["deadline_slack_s"])
        STARTED.append(self._item)
        try:
            return self._ep.start(seed, work)
        finally:
            if getattr(self._ep, "run", None):
                RUN_DIRS.append(str(self._ep.run))

    def _client(self, mode):
        left = self._deadline - time.time()
        if left <= 0.5:
            raise HOST.Infra("D0 episode deadline reached (oracle read)")
        cred = (Path(self._ep.run) / ".sim_rpc_token").read_text().strip()      # read here only; passed on the client's stdin
        p = subprocess.run([str(HOST.PY), str(CLIENT), mode], input=cred + "\n", capture_output=True, text=True, timeout=min(20.0, left), cwd=str(HOST.BENCH), env=self._ep.env)
        out = p.stdout
        j = json.loads(out.strip().splitlines()[-1]) if p.returncode == 0 and out.strip() else None
        if j is None:
            raise RuntimeError(f"oracle client exit {p.returncode}")
        return j

    def _before(self):
        """The simulator TCP just before the observation (the bracket of the synchronized frame guard)."""
        if getattr(self._ep, "backend", None) == "fake":
            return {}
        try:
            j = self._client("tcp")
            return {"sim_tcp_before": j.get("sim_tcp_world"), "sim_time_before": j.get("sim_time")}
        except HOST.Infra:
            raise
        except Exception as e:  # noqa: BLE001
            return {"before_fault": f"{type(e).__name__}"[:60]}

    def _truth(self, o):
        if getattr(self._ep, "backend", None) == "fake":                  # CPU stand-in: its own invented geometry; no frame check
            hx, hy = self._ep.hole
            p = np.array(self._ep.pos, dtype=np.float64)
            z = np.array([0.0, 0.0, 1.0])
            return {"peg_end": p, "peg_axis": z, "hole_top": np.array([hx, hy, 0.0]), "hole_axis": z, "tcp": np.array(O.W_FROM_B) @ np.asarray(o["eef_pose"])[:3]}, {"frame_check": None}
        j = self._client("full")
        t = O.truth(j["frames"], o["eef_pose"])
        return t, {"frame_check": O.frame_check(t), "progress": j.get("progress"), "metrics": j.get("metrics"), "sim_time": j.get("sim_time"), "sim_tcp_world": j.get("sim_tcp_world"),
                   "sim_success": j.get("success")}

    def observe(self):
        before = self._before()
        o = self._ep.observe()
        t0, row = time.time(), {"i": len(self._rows), "t": round(time.time() - self._t0, 3), **before}
        try:
            t, extra = self._truth(o)
            row.update({k: np.asarray(v).round(7).tolist() for k, v in t.items()}, **extra)
            row["r_true"] = (np.asarray(t["peg_end"]) - np.asarray(t["hole_top"])).round(7).tolist()
            if self._cfg["tier"] == "T1" and extra["frame_check"] is not False:
                inj = (self._cfg.get("inject") or {}).get(self._item)
                d = O.deliver(t, inj)
                o["oracle"] = d
                row["delivered"] = {k: np.asarray(v).round(7).tolist() for k, v in d.items()}
                row["inject"] = inj
            row["delivered_to_controller"] = "oracle" in o
        except HOST.Infra:
            raise
        except Exception as e:  # noqa: BLE001  (no oracle this step: T1 fails closed in the controller; logged as an oracle fault)
            row["oracle_fault"] = f"{type(e).__name__}: {e}"[:200]
            row["delivered_to_controller"] = False
        row["oracle_s"] = round(time.time() - t0, 3)
        self._rows.append(row)
        return o

    def _save(self, end, official):
        bad = ["episode aborted by an infrastructure fault"] if end == "abort" else []
        try:
            bad += integrity(self._rows, self._cfg["tier"], official, getattr(self._ep, "last", None), time.time() - self._t0, {**INTEGRITY, **(self._cfg.get("integrity_override") or {})},
                             require_sync=getattr(self._ep, "backend", None) != "fake")
        except Exception as e:  # noqa: BLE001
            bad.append(f"integrity check error ({type(e).__name__})")
        s = self._cfg["storage"]
        try:                                                              # finalization: every writer of this episode has finished (verdict, trace and log are written after)
            if stage_bytes(s) + len(STARTED) * int(s["record_reserve_bytes"]) + int(s.get("after_bytes", 0)) > int(s["cap_bytes"]):
                bad.append("storage: the stage total after this episode leaves no room for the records within the authorized cap")
        except Exception as e:  # noqa: BLE001
            bad.append(f"storage finalization check error ({type(e).__name__})")
        HALT.extend(bad)
        try:
            d = Path(self._cfg["oracle_dir"]) / str(self._label)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{self._item}.json").write_text(json.dumps({"schema": "m10-oracle-log/1", "provenance": "oracle_diagnostic", "tier": self._cfg["tier"], "item": self._item,
                                                              "end": end, "integrity": {"failures": bad, "classes": classify(bad), "thresholds": {**INTEGRITY, **(self._cfg.get("integrity_override") or {})}},
                                                              "episode_s": round(time.time() - self._t0, 2), "rows": self._rows}, default=str) + "\n")
        except Exception:  # noqa: BLE001
            HALT.append("oracle log not written")
        if HALT:
            try:
                hf = Path(self._cfg["halt_file"])
                hf.parent.mkdir(parents=True, exist_ok=True)
                with open(hf, "a") as f:
                    f.write(json.dumps({"item": self._item, "label": self._label, "failures": list(HALT), "classes": classify(list(HALT)), "t": round(time.time(), 1)}) + "\n")
            except Exception:  # noqa: BLE001
                pass                                                      # the in-process HALT still stops this host; the runner also re-checks every oracle log

    def stop(self):
        off = None
        try:
            off = self._ep.stop()
            return off
        finally:
            self._save("stop", off)

    def abort(self):
        try:
            return self._ep.abort()
        finally:
            self._save("abort", None)


class EventRecorder(T.Recorder):
    """The M9 recorder; a phase change reported in the evidence keeps that observation's images as a keyframe."""

    def keep_decision(self, out):
        super().keep_decision(out)
        m = re.search(r" ph=(P\d)", self._dec[-1]["evidence"])
        ph, prev = (m.group(1) if m else None), self.__dict__.get("_ph")
        if ph and ph != prev:
            ev = self.__dict__.setdefault("_events", [])
            if prev is not None and len(ev) < EVENT_KEYFRAMES and self._last is not None:
                self._frames.setdefault(self._last[0], self._last[1])
                ev.append(self._last[0])
            self._ph = ph


def episode():
    return EventRecorder(OracleProxy(T._episode(), CFG))


def checked_score(m, bad):
    if bad:
        return {"host_error": "refused: " + "; ".join(bad)}
    if O.sha(Path(m["program"]).read_text()) != CFG["program_sha256"]:
        return {"host_error": "refused: the program is not the one this D0 host was configured for"}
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
            r = OPS[m["op"]](m) if m.get("op") in OPS else {"host_error": f"refused: op {m.get('op')!r} is not served by the D0 host"}
        except Exception as e:  # noqa: BLE001
            r = {"host_error": f"{type(e).__name__}: {e}"[-600:]}
        HOST.TH.OUT.write(json.dumps({**r, "host_s": round(time.time() - t, 2)}, default=str) + "\n")
