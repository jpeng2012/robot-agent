#!/usr/bin/env python3
"""SCALE001-M9-R1-D0 timed trace host (policy environment; started by m9_d0.D0TraceToolHost with an allowlisted
environment, never a credential). Diagnostic only: no M9-R1 session uses this file.

This is m9_trace_host.py, imported and NOT changed: the same Recorder class around the same frozen host. The one addition
is a clock on both sides of the recorder, so that its cost is measured and not estimated:

  inner   a proxy around the frozen host's episode object, inside the recorder: how long the episode's own start,
          observe, execute and stop took
  outer   a proxy around the recorder: how long the same calls took as the frozen host saw them

outer - inner is what the recorder added to each call (copies during the episode; compression and the three files after
the verdict). The capability-call function is timed the same way. One small file per scored episode goes to
<trace directory>/../recorder_timing/<label>/<item>.json after the trace has been written. A fault here is swallowed."""
import json
import os
import sys
import time

import m9_trace_host as T

HOST = T.HOST
TIMING = T.TRACES.with_name("recorder_timing")
CALLS = ("start", "observe", "execute", "stop", "abort")


class Timed:
    """Forwards everything; adds up the time of the five episode calls under `side`."""

    def __init__(self, obj, log, side):
        self._o, self._log, self._side = obj, log, side

    def __getattr__(self, name):
        v = getattr(self._o, name)
        if name not in CALLS:
            return v

        def call(*a):
            t = time.perf_counter()
            try:
                return v(*a)
            finally:
                k = f"{self._side}_{name}"
                self._log[k + "_s"] = self._log.get(k + "_s", 0.0) + time.perf_counter() - t
                self._log[k + "_n"] = self._log.get(k + "_n", 0) + 1
                if self._side == "outer" and name in ("stop", "abort"):
                    _save(self._o, self._log)
        return call


def _save(rec, log):
    try:
        label, item = rec.__dict__["_label"], rec.__dict__["_item"]      # scored episodes only (the recorder set them)
        d = TIMING / label
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{item}.json").write_text(json.dumps({k: round(v, 6) if isinstance(v, float) else v for k, v in sorted(log.items())}) + "\n")
    except Exception:  # noqa: BLE001
        pass


LOG = {}
_inner_cell = T._cell


def timed_inner_cell(sb, call):
    t = time.perf_counter()
    try:
        return _inner_cell(sb, call)
    finally:
        LOG["inner_cell_s"] = LOG.get("inner_cell_s", 0.0) + time.perf_counter() - t


def episode():
    LOG.clear()
    return Timed(T.Recorder(Timed(T._episode(), LOG, "inner")), LOG, "outer")


def cell(sb, call):
    t = time.perf_counter()
    try:
        return T.cell(sb, call)
    finally:
        LOG["outer_cell_s"] = LOG.get("outer_cell_s", 0.0) + time.perf_counter() - t


if __name__ == "__main__":
    assert not any(w in k.upper() for k in os.environ for w in ("ANTHROPIC", "API_KEY", "TOKEN", "SECRET")), "the tool host must not hold credentials"
    assert {"keyframe_observations", "episode_bytes", "directory_bytes", "disk_margin_gb"} <= set(T.LIMITS) and T.TRACES.resolve() != HOST.EVIDENCE.resolve() and HOST.EVIDENCE.resolve() not in T.TRACES.resolve().parents, "trace directory and limits"
    T._cell = timed_inner_cell
    HOST._episode, HOST._cell = episode, cell
    for line in sys.stdin:
        m = json.loads(line)
        t = time.time()
        try:
            r = HOST.OPS[m["op"]](m)
        except Exception as e:  # noqa: BLE001
            r = {"host_error": f"{type(e).__name__}: {e}"[-600:]}
        HOST.TH.OUT.write(json.dumps({**r, "host_s": round(time.time() - t, 2)}, default=str) + "\n")
