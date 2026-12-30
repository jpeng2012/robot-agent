#!/usr/bin/env python3
"""SCALE001-M6-R2 cloth tool host (policy environment; started by m6_cloth.harness()["ToolHost"] with an allowlisted
environment, never a credential, holding ONE served partition). JSON lines on stdin, one JSON line per request on the
original stdout (library prints go to stderr), the same ops as the insertion host:

  bounds                                  the capability limits
  run_python {code}                       the analysis sandbox over the practice evidence (scale001_m3_toolhost, unchanged)
  check {program, case, work}             load, reset and one step of a capability on a collected item, no simulator
  collect [deadline]                      the evidence: history.npz and trigger_obs.npz of every item (one observation each)
  score {program, label} [deadline]       every item of the partition: one official episode each, official verdict,
                                          trusted record (never overwritten, hash-chained index), practice feedback

`deadline` (M6-A0, amendment 1) is an absolute time.monotonic() value set by the launcher at its reservation. Each
episode's server deadline is computed once from it (m6_r2.server_deadline), so a restart of a faulted scene build does
not reset it; an episode is not started without the reserve one episode needs; a server still running at its deadline
is killed by the driver's watchdog and the episode is an infrastructure error, recorded like any other. Without a
deadline (M6-R2 tooling) nothing changes.

An episode: the capability runs in the existing capability sandbox; every chunk is validated by m6_cloth_safety
against the frozen contract BEFORE any row is sent; the cloth simulator process (m6_r2 driver, episode server of
scale001_eval_recorder_m6r2.py) steps the rows and applies the contract's after-step stop rules. When the capability
ends (completed, failed, budget, error, rejection) the robot holds the last executed row to the episode's last step and
the official scorer reads the whole episode; after a safety stop nothing more is stepped and nothing is scored.

Trace (the M9 recorder design): observations (time, step, 14 state values), validated chunks, decisions, how the
episode ended, the official record, two camera keyframes (first and last observation); attachment flags only in a
separate `privileged_diagnostic` block. Written after the verdict to M6_CLOTH_TRACES, never to the evidence directory.

EPISODE backends: `official` (the simulator, through the driver and its authorization) or `fake` (CPU stand-in with no
physics, for protocol tests only; a record made with it says so)."""
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_m3_toolhost as TH  # noqa: E402  (redirects library prints to stderr; replies on TH.OUT)
import numpy as np  # noqa: E402
import scale001_m3_runtime as RT  # noqa: E402
import m6_cloth as CL  # noqa: E402
import m6_cloth_safety as S  # noqa: E402

PART, LABEL, EPISODE = os.environ.get("M6_CLOTH_PARTITION", ""), os.environ.get("M6_CLOTH_LABEL", "cloth"), os.environ.get("M6_CLOTH_EPISODE", "official")
RECORDS, EVIDENCE, TRACES = (Path(os.environ.get(k, "/nonexistent")) for k in ("M6_CLOTH_RECORDS", "M6_CLOTH_EVIDENCE", "M6_CLOTH_TRACES"))
TH.EVIDENCE = EVIDENCE
B = CL.BOUNDS
TRACE_LIMITS = {"episode_bytes": 4_000_000, "keyframes": ("first", "last")}
HOME = [0.0] * 6 + [1.0] + [0.0] * 6 + [1.0]


class Infra(Exception):
    """The episode could not be run for a reason that is not the capability's."""


def _items():
    proto = CL.protocol()
    if PART not in CL.SERVED:
        raise CL.ProtocolError(f"partition {PART!r} is not served by a cloth host")
    return proto, CL.resolve(PART, proto)


# ------------------------------------------------------------------ episodes
class OfficialEpisode:
    backend = "official"

    def start(self, item, garment, index, work, save=True, deadline=None):
        """One retry when the server dies while building the scene (before any step): M6-R2 observed intermittent faults
        of the native USD parser at that point. Any other failure, or a second one, is an infrastructure error.
        With an operation deadline, both attempts share ONE server deadline computed here, before the first."""
        import m6_r2 as DRV
        self.drv, self.work, self.attempts = DRV, Path(work), []
        try:
            sd = None if deadline is None else DRV.server_deadline(deadline, "score" if save else "collect")
        except DRV.Refused as e:
            raise Infra(f"refused: {e}") from None
        for attempt in range(2):
            try:
                self.h = DRV.open_server({"garment": garment, "state_index": index, "label": f"{LABEL}_{item}_{int(time.time())}_{attempt}", "save": save}, deadline=sd)
            except DRV.Refused as e:
                raise Infra(f"refused: {e}") from None
            try:
                r = self.drv.ask(self.h, {"op": "start"})
            except RuntimeError as e:
                rec = DRV.close_server(self.h)
                self.attempts.append({"attempt": attempt, "error": str(e)[:200], "returncode": rec.get("returncode")})
                continue
            if not r.get("ok") or r.get("model_check"):
                DRV.close_server(self.h)
                raise Infra(f"episode server start: {r.get('error') or r.get('model_check')}")
            return
        raise Infra(f"the episode server failed to start twice: {self.attempts}")

    def _ask(self, m):
        try:
            r = self.drv.ask(self.h, m)
        except RuntimeError as e:
            raise Infra(str(e)) from None
        if not r.get("ok"):
            raise Infra(f"episode server: {r.get('error')}")
        return r

    def observe(self):
        path = self.work / "raw_obs.npz"
        r = self._ask({"op": "observe", "path": str(path)})
        z = np.load(path)
        o = {"state": z["state"], "images": {k.split("/")[1]: z[k] for k in z.files if k.startswith("images/")}}
        path.unlink()
        return o, r["step"]

    def execute(self, rows):
        return self._ask({"op": "execute", "rows": rows})

    def finish(self, hold):
        return self._ask({"op": "finish", "hold": hold})

    def close(self):
        try:
            if self.h["proc"].poll() is None:
                self.drv.ask(self.h, {"op": "abort"})
        except Exception:  # noqa: BLE001
            pass
        return self.drv.close_server(self.h)


class FakeEpisode:
    """CPU protocol stand-in: the state follows the commands at once, images are blank, the 'verdict' is invented and
    marked as such. Not physics; never evidence about cloth."""
    backend = "fake"

    def start(self, item, garment, index, work, save=True, deadline=None):
        self.state, self.n, self.stop_at = np.array(HOME), 0, int(os.environ.get("M6_FAKE_STOP_AT", "0"))

    def observe(self):
        return {"state": self.state.copy(), "images": {c: np.zeros((8, 8, 3), np.uint8) for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")}}, self.n

    def execute(self, rows):
        for k, r in enumerate(rows):
            self.state, self.n = np.asarray(r, dtype=np.float64), self.n + 1
            if self.stop_at and self.n >= self.stop_at:
                return {"status": "stopped", "reason": "fake stop", "executed": k + 1, "steps_done": self.n, "privileged": {"attached_last": [0, 0]}}
        return {"status": "completed", "executed": len(rows), "steps_done": self.n, "privileged": {"attached_last": [0, 0]}}

    def finish(self, hold):
        self.n = B["episode_steps"]
        return {"stopped": None, "official": {"success": False, "terminal": {"fold_quality": -1.0}, "fake": True}, "retained": None}

    def close(self):
        return {}


def _episode():
    if EPISODE not in ("official", "fake"):
        raise Infra(f"unknown episode backend {EPISODE!r}")
    return OfficialEpisode() if EPISODE == "official" else FakeEpisode()


# ------------------------------------------------------------------ one capability, one episode
def _history():
    K = S.kinematics()
    return {"instruction": CL.INSTRUCTION, "limits": {"arm_lower_rad": np.asarray(K.d["arm_lower_rad"]), "arm_upper_rad": np.asarray(K.d["arm_upper_rad"]), "step_limit_rad": np.float64(B["step_limit_rad"]),
                                                     "max_chunk": np.int64(B["max_chunk"]), "episode_steps": np.int64(B["episode_steps"])}, "frames": {}}


def _cell(sb, call):
    return RT._cell(sb, f"print({RT.SENT!r} + __import__('json').dumps({call}))")


def _obs_record(o, step, last):
    return {"step": step, "instruction": CL.INSTRUCTION, "remaining_steps": B["episode_steps"] - step, "state": o["state"], "last_action": np.asarray(last, dtype=np.float64), "images": o["images"]}


def run_episode(program, item, garment, index, work, deadline=None):
    """The full trusted row of one episode. The verdict is the official scorer's."""
    prog, work = Path(program), Path(work)
    (work / "obs").mkdir(parents=True, exist_ok=True)
    C, K = S.contract(), S.kinematics()
    ep, sb, t0 = _episode(), None, time.time()
    row = {"ended": None, "detail": "", "commands": 0, "validated_commands": 0, "chunks": 0, "rejected": [], "evidence": "", "compute_s": 0.0, "safety_stop": None}
    trace = {"observations": [], "chunks": [], "decisions": [], "keyframes": {}, "privileged_diagnostic": {"attach": []}}
    ep.start(item, garment, index, work, deadline=deadline)
    fin = None
    try:
        o, step = ep.observe()
        last = [float(v) for v in o["state"]]
        trace["keyframes"]["first"] = o["images"]
        sb = RT.open_sandbox([(prog.parent, "/cap"), (work / "obs", "/obs")], limits={"cell_timeout_s": B["call_timeout_s"]})
        RT.write_npz(work / "obs" / "history.npz", _history())
        res, err, _, wall = _cell(sb, f"cap_load('/cap/{prog.name}')")
        if not err:
            res, err, _, wall = _cell(sb, f"cap_reset({CL.INSTRUCTION!r}, '/obs/history.npz')")
        if err:
            row.update(ended="capability_error", detail=err[-600:])
        first = True
        while row["ended"] is None:
            left = B["episode_steps"] - row["commands"]
            if left <= 0 or row["compute_s"] >= B["episode_compute_s"]:
                row["ended"] = "command_budget" if left <= 0 else "compute_budget"
                break
            if not first:
                o, step = ep.observe()
            first = False
            trace["observations"].append({"t": round(time.time() - t0, 3), "step": step, "state": [round(float(v), 6) for v in o["state"]]})
            trace["keyframes"]["last"] = o["images"]
            RT.write_npz(work / "obs" / "obs.npz", _obs_record(o, step, last))
            res, err, prints, wall = _cell(sb, f"cap_step('/obs/obs.npz', {left})")
            row["compute_s"] += wall
            d = res if isinstance(res, dict) else {}
            trace["decisions"].append({"observation": len(trace["observations"]) - 1, "status": str(d.get("status"))[:20], "evidence": str(d.get("evidence", ""))[:300], "error": bool(err), "compute_s": round(wall, 4),
                                       "actions": None if d.get("actions") is None else len(d["actions"]) if isinstance(d.get("actions"), list) else "not a list"})
            if err or not isinstance(res, dict):
                row.update(ended="capability_error", detail=(err or "no decision")[-600:])
                break
            row["evidence"] = str(res.get("evidence", ""))[:300]
            st, acts = res.get("status"), res.get("actions")
            if st not in CL.STATUSES:
                row.update(ended="capability_error", detail=f"invalid status {st!r}")
            elif st != "continue":
                row["ended"] = st
            else:
                bad = S.validate_chunk(acts, last, left, C, K) if acts is not None else ["status 'continue' without actions"]
                if bad:
                    row.update(ended="rejected_action", rejected=bad)       # rejected BEFORE execution: no row of the chunk reached the simulator
                    break
                ts = time.time() - t0
                r = ep.execute(acts)
                row["validated_commands"] += len(acts)
                row["commands"] += int(r["executed"])
                row["chunks"] += 1
                trace["chunks"].append({"t_start": round(ts, 3), "t_end": round(time.time() - t0, 3), "after_observation": len(trace["observations"]) - 1, "rows": [[float(v) for v in x] for x in acts],
                                        "status": r["status"], "reason": r.get("reason"), "executed": r["executed"]})
                trace["privileged_diagnostic"]["attach"].append({"chunk": row["chunks"], **(r.get("privileged") or {})})
                last = [float(v) for v in acts[int(r["executed"]) - 1]]
                if r["status"] == "stopped":
                    row.update(ended="safety_stop", safety_stop=r["reason"])
        if row["ended"] != "safety_stop":
            fin = ep.finish(last)                                         # the robot holds the last executed row to the last step; the official scorer reads the episode
            if fin.get("stopped"):
                row.update(safety_stop=fin["stopped"]["reason"], detail="stopped while holding the last command")
    except RT.CS.SandboxError as e:
        row.update(ended="capability_error", detail=f"sandbox: {e}"[-400:])
        try:
            fin = ep.finish(last)
        except BaseException as e2:                                       # a sibling handler would not catch this: close the server here
            ep.close()
            if isinstance(e2, Infra):
                raise
            raise Infra(f"episode fault ({type(e2).__name__})") from None
        if fin.get("stopped"):                                            # a stop while holding after a sandbox error is a safety stop like any other
            row.update(safety_stop=fin["stopped"]["reason"], detail=f"stopped while holding the last command after a sandbox error: {e}"[-400:])
    except BaseException as e:
        rec = ep.close()
        if isinstance(e, Infra):
            raise
        sys.stderr.write(f"episode fault: {type(e).__name__}: {e}\n")
        raise Infra(f"episode fault ({type(e).__name__})") from None
    finally:
        if sb is not None:
            sb.close()
    rec = ep.close()
    off = (fin or {}).get("official")
    out = {**row, "item": item, "official": off, "category": CL.category(row, off), "success": bool(off and off.get("success")), "retained": (fin or {}).get("retained"),
           "wall_s": round(time.time() - t0, 2), "episode_backend": ep.backend, "simulator_record": {k: rec.get(k) for k in ("id", "returncode", "wall_s", "gpu_peak_process_mb", "cleanup")} if rec else None}
    return out, trace


def _write_trace(label, item, row, trace):
    """After the verdict. Text first, then the two keyframes if the episode's byte limit allows."""
    d = TRACES / label
    d.mkdir(parents=True, exist_ok=True)
    meta = {"schema": "m6-cloth-trace/1", "item": item, "ended": row["ended"], "category": row["category"], "declared": row["ended"] if row["ended"] in ("completed", "failed") else None,
            "official": row["official"], "safety_stop": row["safety_stop"], "rejected": row["rejected"], "observations": trace["observations"], "decisions": trace["decisions"], "chunks": trace["chunks"],
            "privileged_diagnostic": trace["privileged_diagnostic"], "runtime_fields": ["observations", "decisions", "chunks", "keyframes"], "trusted_fields": ["official", "privileged_diagnostic"]}
    text = json.dumps(meta, sort_keys=True, default=str)
    room = TRACE_LIMITS["episode_bytes"] - len(text)
    frames = {f"{k}/{c}": v for k, imgs in trace["keyframes"].items() for c, v in imgs.items()}
    import io
    buf = io.BytesIO()
    np.savez_compressed(buf, **frames)
    if frames and buf.tell() < room:                                  # the compressed size is what is written
        (d / f"{item}.frames.npz").write_bytes(buf.getvalue())
    else:
        meta["keyframes_dropped"] = "over the episode byte limit"
        text = json.dumps(meta, sort_keys=True, default=str)
    (d / f"{item}.json").write_text(text + "\n")


# ------------------------------------------------------------------ ops
def collect(deadline=None):
    proto, its = _items()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    done = []
    for item, (g, i) in its.items():
        d, ep = EVIDENCE / item, _episode()
        d.mkdir(exist_ok=True)
        (d / "_work").mkdir(exist_ok=True)
        ep.start(item, g, i, d / "_work", save=False, deadline=deadline)
        try:
            o, step = ep.observe()
        finally:
            ep.close()                                                    # an input recording is not an attempt: no verdict
        RT.write_npz(d / "history.npz", _history())
        RT.write_npz(d / "trigger_obs.npz", _obs_record(o, step, o["state"]))
        shutil.rmtree(d / "_work", ignore_errors=True)
        done.append(item)
    (EVIDENCE / "index.json").write_text(json.dumps({"task": CL.TASK_ID, "items": done, "files": ["history.npz", "trigger_obs.npz"]}, indent=1) + "\n")
    return {"items": done, "episode_backend": EPISODE}


def check(program, case, work):
    prog, d, work = Path(program), EVIDENCE / case, Path(work)
    if case not in _items()[1] or not (d / "trigger_obs.npz").exists():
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
        res, err, prints, wall = _cell(sb, f"cap_reset({CL.INSTRUCTION!r}, '/obs/history.npz')")
        if err:
            return {"stage": "reset", "error": err[-1500:], "prints": prints, "reset_wall_s": round(wall, 2)}
        res, err, prints2, wall2 = _cell(sb, f"cap_step('/obs/obs.npz', {B['episode_steps']})")
        if err or not isinstance(res, dict):
            return {"stage": "step", "error": (err or "no decision")[-1500:], "prints": (prints + prints2)[-1500:]}
        out = {"stage": "done", "status": res.get("status"), "evidence": str(res.get("evidence"))[:500], "n_actions": None if not isinstance(res.get("actions"), list) else len(res["actions"]),
               "reset_wall_s": round(wall, 2), "step_wall_s": round(wall2, 2), "prints": (prints + prints2)[-1500:]}
        if res.get("status") not in CL.STATUSES:
            out["violations"] = [f"invalid status {res.get('status')!r}"]
        elif res.get("status") == "continue":
            state = [float(v) for v in np.load(work / "obs" / "obs.npz")["state"]]
            out["violations"] = S.validate_chunk(res.get("actions"), state, B["episode_steps"], S.contract(), S.kinematics()) if res.get("actions") is not None else ["status 'continue' without actions"]
        return out
    except RT.CS.SandboxError as e:
        return {"stage": "sandbox", "error": str(e)[-800:]}
    finally:
        if sb is not None:
            sb.close()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score(program, label, deadline=None):
    """Every item of this host's partition. Writes the full rows once to <records>/<label>.json, chains the record's
    hash into <records>/index.jsonl, and returns only the practice feedback."""
    proto, its = _items()
    if not label or not all(c.isalnum() or c in "_-" for c in label):
        raise ValueError("label")
    RECORDS.mkdir(parents=True, exist_ok=True)
    rec_path = RECORDS / f"{label}.json"
    if rec_path.exists():
        raise FileExistsError("a scorer record is never overwritten")
    t0, rows, infra, started, psha = time.time(), [], None, 0, _sha(program)
    for item, (g, i) in its.items():
        started += 1
        try:
            row, trace = run_episode(program, item, g, i, RECORDS / "_work" / label / item, deadline)
            rows.append(row)
            try:
                _write_trace(label, item, row, trace)
            except Exception as e:  # noqa: BLE001  (a trace fault never changes a verdict)
                row["trace_fault"] = type(e).__name__
        except Infra as e:
            infra = f"{item}: {e}"[:300]
            break
        finally:
            shutil.rmtree(RECORDS / "_work" / label / item, ignore_errors=True)
    counts = {}
    for r in rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    fb = None
    if infra is None:
        n = len(its)
        fb = {"criteria": {"folded": {"value": round(counts.get("folded", 0) / n, 4)}}, "selection_D": round(1 - counts.get("folded", 0) / n, 4), "eligible": not any(r["safety_stop"] for r in rows),
              "outcomes": {"counts": counts, "items": {r["item"]: CL.practice_feedback(r) for r in rows}}}
    if infra is None and _sha(program) != psha:
        infra, fb = "the program file changed while it was being scored", None
    record = {"schema": "m6-cloth-score/1", "label": label, "task": CL.TASK_ID, "partition": PART, "partitions_sha256": proto["sha256"], "program_sha256": psha, "episode_backend": EPISODE,
              "contract_sha256": S.contract()["sha256"], "scoring_files_sha256": {f.name: _sha(f) for f in CL.EVAL_FILES}, "bounds": B, "items": rows, "feedback": fb, "infrastructure_error": infra,
              "episodes": len(rows), "episodes_started": started, "deadline_monotonic": deadline, "wall_s": round(time.time() - t0, 2), "t": round(time.time(), 1)}
    with open(rec_path, "x") as f:
        f.write(json.dumps(record, indent=1, sort_keys=True, default=str) + "\n")
    idx = RECORDS / "index.jsonl"
    prev = hashlib.sha256(idx.read_text().splitlines()[-1].encode()).hexdigest() if idx.exists() and idx.read_text().strip() else "0" * 64
    with open(idx, "a") as f:
        f.write(json.dumps({"label": label, "record_sha256": _sha(rec_path), "prev": prev}, sort_keys=True) + "\n")
    return {"result": fb, "detail": "infrastructure error during scoring (kept in the scorer record)" if infra else "", "wall_s": record["wall_s"], "episodes": started, "record": str(rec_path), "record_sha256": _sha(rec_path)}


OPS = {"bounds": lambda m: {"bounds": B}, "run_python": lambda m: TH.run_python(m["code"]), "check": lambda m: {"result": check(m["program"], m["case"], m["work"])},
       "collect": lambda m: collect(m.get("deadline")), "score": lambda m: score(m["program"], m["label"], m.get("deadline"))}

if __name__ == "__main__":
    assert not any(w in k.upper() for k in os.environ for w in ("ANTHROPIC", "API_KEY", "TOKEN", "SECRET", "QWEN", "DASHSCOPE")), "the tool host must not hold credentials"
    assert PART in CL.SERVED and TRACES.resolve() != EVIDENCE.resolve() and EVIDENCE.resolve() not in TRACES.resolve().parents, "partition, trace directory"
    for line in sys.stdin:
        m = json.loads(line)
        t = time.time()
        try:
            r = OPS[m["op"]](m)
        except Exception as e:  # noqa: BLE001
            r = {"host_error": f"{type(e).__name__}: {e}"[-600:]}
        TH.OUT.write(json.dumps({**r, "host_s": round(time.time() - t, 2)}, default=str) + "\n")
