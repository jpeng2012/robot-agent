#!/usr/bin/env python3
"""SCALE001-M9-R1 trace-retaining insertion tool host (policy environment; started by m9_r1.TraceToolHost with an
allowlisted environment, never a credential). PREPARED, NOT RUN ON THE SIMULATOR.

This is m8_insert_host.py, imported and NOT changed (its file hash stays the one every scorer record names), with one
addition that is the same for every arm: what already passes through the host during a scored episode is kept in
memory and written to a trusted trace directory AFTER the episode's verdict has been read.

  what is kept      every observation the capability was given (time, pose, joints, wrench, fingertip values, motion
                    status), every validated chunk that was executed (the command rows, start and end time, the motion
                    server's result), every decision the capability returned (status, evidence string, prints), and a
                    bounded, fixed set of camera keyframes.
  what is not       nothing is polled: there is one observation per capability step, as before. No simulator state, no
                    benchmark file, no seed and no path is read or stored. No video is rendered.
  where             M9_TRACE_DIR/<score label>/<item>.json + .numeric.json.gz (+ .frames.npz). The directory is not the evidence
                    directory, so neither the analysis sandbox nor a capability can see it.
  limits            M9_TRACE_LIMITS (JSON, set by the trusted caller): keyframe observation indices, bytes per episode,
                    bytes per directory, physical free-disk margin. Over a limit the keyframes are dropped first, then
                    the numeric arrays; the reason is written in the .json.
  cannot change     the recorder never raises into the episode, never alters or delays an observation or a command
                    before the verdict, and returns the wrapped episode's own objects unchanged. A recorder fault is
                    recorded and the episode goes on."""
import gzip
import json
import os
import shutil
import sys
import time
from pathlib import Path

import m8_insert_host as HOST  # the frozen host: its ops, its episodes, its scorer (imports numpy and redirects prints to stderr)
import numpy as np

SCHEMA = "m9r1-trace/1"
TRACES = Path(os.environ.get("M9_TRACE_DIR", "/nonexistent"))
LIMITS = json.loads(os.environ.get("M9_TRACE_LIMITS", "{}"))
CAMS = ("head", "left_wrist", "right_wrist")
NUM = {"wrench": ("wrench", 6), "eef_pose": ("eef_pose", 6), "joint_angles": ("joint_angles", 7)}
TIP = {"tip_force_n": ("force_n", 3), "tip_lever_arm_torque_nm": ("lever_arm_torque_nm", 3)}


def _dir_bytes(d):
    return sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file()) if Path(d).is_dir() else 0


class Recorder:
    """A proxy around one episode object of the frozen host. Every call goes to the episode first and its result is
    returned as it is; what is kept is a copy."""
    current = None

    def __init__(self, ep):
        self._ep, self._on, self._fault = ep, False, None

    def __getattr__(self, name):
        return getattr(self._ep, name)

    def _safe(self, fn, *a):
        try:
            fn(*a)
        except Exception as e:  # noqa: BLE001  (a recorder fault never reaches the episode)
            self._fault = self._fault or f"{type(e).__name__}"[:80]

    def _begin(self, work):
        rel = Path(work).resolve().relative_to((HOST.RECORDS / "_work").resolve()).parts      # scored episodes only: <records>/_work/<label>/<item>
        if len(rel) != 2:
            return
        self._label, self._item = rel
        self._obs, self._chunks, self._dec, self._frames, self._last = [], [], [], {}, None
        self._on = True

    def start(self, seed, work):
        self._t0 = time.time()
        self._safe(self._begin, work)
        Recorder.current = self if self._on else None
        try:
            return self._ep.start(seed, work)
        except BaseException:                                             # an episode that did not start has no trace
            Recorder.current, self._on = None, False
            raise

    def _keep_obs(self, o):
        i, t = len(self._obs), o["tip"]
        row = {"t": time.time() - self._t0, "elapsed_s": float(o["elapsed_s"]), "soft_force_n": float(o["soft_force_n"]), "pad_gap_m": float(t["pad_gap_m"]), "sample_skew_s": float(t["sample_skew_s"]),
               "ready": bool(o["motion"]["ready"]), "homed": bool(o["motion"]["homed"]), "mode": str(o["motion"]["mode"])[:40], "fault": str(o["motion"]["fault"])[:80],
               **{k: np.array(o[src], dtype=np.float64).reshape(n) for k, (src, n) in NUM.items()}, **{k: np.array(t[src], dtype=np.float64).reshape(n) for k, (src, n) in TIP.items()},
               "tip_torque_native_left": np.array(t["torque_native"]["left"], dtype=np.float64).reshape(3), "tip_torque_native_right": np.array(t["torque_native"]["right"], dtype=np.float64).reshape(3)}
        self._obs.append(row)
        imgs = {c: o["images"][c] for c in CAMS}                          # references: the host creates new arrays for every observation and does not write into them
        if i in LIMITS.get("keyframe_observations", []):
            self._frames[i] = imgs
        self._last = (i, imgs)

    def observe(self):
        o = self._ep.observe()
        if self._on:
            self._safe(self._keep_obs, o)
        return o

    def execute(self, rows):
        t0 = time.time() - self._t0
        res = self._ep.execute(rows)
        if self._on:
            self._safe(lambda: self._chunks.append({"t_start": t0, "t_end": time.time() - self._t0, "after_observation": len(self._obs) - 1, "rows": [[float(v) for v in r] for r in rows],
                                                    "status": str(res.get("status")), "reason": str(res.get("reason") or "")[:80]}))
        return res

    def keep_decision(self, out):
        res, err, prints, wall = out
        d = res if isinstance(res, dict) else {}
        self._dec.append({"observation": len(self._obs) - 1, "status": str(d.get("status"))[:20], "evidence": str(d.get("evidence", ""))[:300], "actions": None if d.get("actions") is None else len(d["actions"]),
                          "error": bool(err), "prints": str(prints or "")[-300:], "compute_s": round(float(wall), 4)})

    def _write(self, ended_by, official):
        """After the verdict (or the abort). Text first, then numbers, then keyframes; each under the limits."""
        Recorder.current = None
        if not self._on:
            return
        self._on = False
        d = TRACES / self._label
        d.mkdir(parents=True, exist_ok=True)
        base, n, dropped = d / self._item, len(self._obs), []
        free_gb = shutil.disk_usage(str(d)).free / 1e9
        room = min(int(LIMITS["episode_bytes"]), int(LIMITS["directory_bytes"]) - _dir_bytes(TRACES)) if free_gb >= float(LIMITS["disk_margin_gb"]) else 0
        cmds = [r for c in self._chunks for r in c["rows"]]
        arrays = {"obs_t": np.array([o["t"] for o in self._obs]), "obs_elapsed_s": np.array([o["elapsed_s"] for o in self._obs]), "obs_soft_force_n": np.array([o["soft_force_n"] for o in self._obs]),
                  "obs_pad_gap_m": np.array([o["pad_gap_m"] for o in self._obs]), "obs_sample_skew_s": np.array([o["sample_skew_s"] for o in self._obs]),
                  "obs_ready": np.array([o["ready"] for o in self._obs], dtype=bool), "obs_homed": np.array([o["homed"] for o in self._obs], dtype=bool),
                  **{f"obs_{k}": np.array([o[k] for o in self._obs]).reshape(n, -1) for k in [*NUM, *TIP, "tip_torque_native_left", "tip_torque_native_right"]},
                  "commands": np.array(cmds, dtype=np.float64).reshape(len(cmds), 8), "command_chunk": np.array([i for i, c in enumerate(self._chunks) for _ in c["rows"]], dtype=np.int64),
                  "chunk_t_start": np.array([c["t_start"] for c in self._chunks]), "chunk_t_end": np.array([c["t_end"] for c in self._chunks]), "chunk_after_observation": np.array([c["after_observation"] for c in self._chunks], dtype=np.int64)}
        frames = dict(self._frames)
        if self._last is not None:
            frames.setdefault(self._last[0], self._last[1])               # the final observation is always a keyframe
        meta = {"schema": SCHEMA, "label": self._label, "item": self._item, "partition": HOST.PART, "episode_backend": getattr(self._ep, "backend", None), "ended_by": ended_by,
                "official_verdict_read": isinstance(official, dict), "observations": n, "chunks": [{k: c[k] for k in ("after_observation", "status", "reason")} | {"commands": len(c["rows"])} for c in self._chunks],
                "commands": len(cmds), "decisions": self._dec, "motion": [{"mode": o["mode"], "fault": o["fault"]} for o in self._obs],
                "observation_rate": "one observation per capability step (after each executed chunk); nothing is polled in between", "recorder_fault": self._fault,
                "limits": LIMITS, "files": {}, "dropped": dropped}
        used = 0
        for name, kind, data in (("numeric.json.gz", "numeric", arrays), ("frames.npz", "keyframes", {f"o{i:03d}_{c}": np.asarray(v[c], dtype=np.uint8) for i, v in sorted(frames.items()) for c in CAMS})):
            f = Path(f"{base}.{name}")
            if kind == "keyframes" and not frames:
                continue
            raw = sum(a.nbytes for a in data.values())
            if used + raw > room:                                         # decided on the uncompressed size, before anything is written
                dropped.append({"what": kind, "why": "storage limit" if free_gb >= float(LIMITS["disk_margin_gb"]) else "physical disk margin", "uncompressed_bytes": raw})
                continue
            tmp = Path(f"{base}.tmp.{name}")
            if kind == "numeric":                                         # gzip of JSON: readable by the trusted process without numpy
                with gzip.GzipFile(tmp, "wb", mtime=0) as g:
                    g.write(json.dumps({k: a.tolist() for k, a in data.items()}, sort_keys=True).encode())
            else:
                np.savez_compressed(tmp, **data)
            os.replace(tmp, f)
            used += f.stat().st_size
            meta["files"][name] = {"bytes": f.stat().st_size, "uncompressed_bytes": raw}
        if frames and "frames.npz" in meta["files"]:
            meta["keyframe_observations"] = sorted(frames)
        tmp = Path(f"{base}.tmp.json")
        tmp.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, f"{base}.json")

    def stop(self):
        off = None
        try:
            off = self._ep.stop()
            return off
        finally:
            self._safe(self._write, "stop", off)

    def abort(self):
        try:
            return self._ep.abort()
        finally:
            self._safe(self._write, "abort", None)


_episode, _cell = HOST._episode, HOST._cell


def episode():
    return Recorder(_episode())


def cell(sb, call):
    out = _cell(sb, call)
    rec = Recorder.current
    if rec is not None and "cap_step(" in call:
        rec._safe(rec.keep_decision, out)
    return out


if __name__ == "__main__":
    assert not any(w in k.upper() for k in os.environ for w in ("ANTHROPIC", "API_KEY", "TOKEN", "SECRET")), "the tool host must not hold credentials"
    assert {"keyframe_observations", "episode_bytes", "directory_bytes", "disk_margin_gb"} <= set(LIMITS) and TRACES.resolve() != HOST.EVIDENCE.resolve() and HOST.EVIDENCE.resolve() not in TRACES.resolve().parents, "trace directory and limits"
    HOST._episode, HOST._cell = episode, cell
    for line in sys.stdin:
        m = json.loads(line)
        t = time.time()
        try:
            r = HOST.OPS[m["op"]](m)
        except Exception as e:  # noqa: BLE001
            r = {"host_error": f"{type(e).__name__}: {e}"[-600:]}
        HOST.TH.OUT.write(json.dumps({**r, "host_s": round(time.time() - t, 2)}, default=str) + "\n")
