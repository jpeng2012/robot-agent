#!/usr/bin/env python3
"""SCALE001-M4 acquisition tool host (policy-venv; started by scale001_m4r1_coder.py WITHOUT any ANTHROPIC* variable).
The M3 tool host (scale001_m3_toolhost.py, unchanged, imported) with the M4 acquisition evidence and one new op:

  {"op": "bounds"}                                   -> {"bounds": frozen M3 runtime bounds}
  {"op": "run_python", "code": str}                  -> M3 analysis sandbox, /evidence = M4 acquisition evidence
  {"op": "check", "program", "case", "work"}         -> M3 offline check (reset + first step, chunk validated; no simulator)
  {"op": "score", "program": path, "label": str}     -> scale001_m4r1_scorer.score on the ACQUISITION items only; the
                                                        per-item privileged rows stay in the scorer's record

The host holds ONLY the acquisition item file (M4_ACQ_ITEMS) and its evidence (M4_ACQ_EVIDENCE); no development or
confirmation partition exists in this process."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_m3_toolhost as TH  # noqa: E402  (redirects library prints to stderr; replies on TH.OUT)

ITEMS = Path(os.environ.get("M4_ACQ_ITEMS", "/nonexistent"))
TH.EVIDENCE = Path(os.environ.get("M4_ACQ_EVIDENCE", "/nonexistent"))
GPU_CAP_H = float(os.environ.get("M4_ACQ_GPU_CAP_H", "4.0"))    # A1 acquisition-scoring GPU allowance
WORST_SCORE_H = 0.45                                            # every item using its full 300-step budget (M4-R1 measured ~55 s/item)


def _scored_h():
    import scale001_m4r1_driver as DRV
    if not os.path.exists(DRV.LEDGER):
        return 0.0
    return sum(json.loads(l)["wall_s"] for l in open(DRV.LEDGER) if '"acquisition_score"' in l) / 3600


PEAK_GB, PROJECT_CEILING_GB, DISK_MARGIN_GB = 0.5, 45.0, 20.0     # per-score peak / kept growth after compaction (M4-A1 disk audit)


class Compact:
    """M4-A1 storage rule (prospective, docs/scale001/m4a1/disk_readiness.json): wraps the scene port; per item it keeps
    the trigger observation (construct) and the LAST step observation; the intermediate per-step observation images
    (transient candidate inputs, never used by scoring or by any declared analysis) are deleted when the next item
    starts and at close. Scoring is unchanged (scale001_m4r1_scorer.py is not modified).
    M4-V1 cleanup fix (A1 incident): obs/ is created by the HOST with mode 0777 before the first scene request (the
    scene server only creates it if absent), so the host can delete files the container writes as root; a deletion
    that is still refused falls back to `rm` inside the scene container; a deletion failure never aborts a score or
    prevents closing the port (it is counted in compaction.json); close() ALWAYS closes the real port (which removes the
    container and books its GPU wall time)."""

    def __init__(self, port):
        self.port, self.dir, self.cur, self.pruned = port, port.dir, [], {"files": 0, "bytes": 0, "via_container": 0, "not_deleted": 0, "obs_dir_mode": None}
        obs = Path(self.dir) / "obs"
        obs.mkdir(exist_ok=True)
        try:
            os.chmod(obs, 0o777)
        except PermissionError:                                    # the container created it first: fix it from inside
            subprocess.run(["docker", "exec", getattr(port, "name", ""), "chmod", "777", "/out/obs"], capture_output=True, timeout=60)
        self.pruned["obs_dir_mode"] = oct(obs.stat().st_mode & 0o777)

    def __call__(self, **req):
        if req.get("op") == "construct":
            self._prune()
        r = self.port(**req)
        if req.get("op") == "step" and r.get("obs"):
            self.cur.append(r["obs"])
        return r

    def _prune(self):
        refused = []
        for p in self.cur[:-1]:                                    # the observation the provider received last is kept
            hp = Path(self.port.host_path(p))
            if not hp.exists():
                continue
            n = hp.stat().st_size
            try:
                hp.unlink()
            except PermissionError:
                refused.append((p, n))
                continue
            self.pruned["files"] += 1
            self.pruned["bytes"] += n
        if refused:
            r = subprocess.run(["docker", "exec", getattr(self.port, "name", ""), "rm", "-f", *[p for p, _ in refused]], capture_output=True, timeout=120)
            for p, n in refused:
                if r.returncode == 0 and not Path(self.port.host_path(p)).exists():
                    self.pruned["files"] += 1
                    self.pruned["bytes"] += n
                    self.pruned["via_container"] += 1
                else:
                    self.pruned["not_deleted"] += 1
        self.cur = []

    def host_path(self, p):
        return self.port.host_path(p)

    def close(self):
        try:
            self._prune()
        except Exception as e:  # noqa: BLE001
            self.pruned["prune_error"] = f"{type(e).__name__}: {e}"[-300:]
        try:
            (Path(self.dir) / "compaction.json").write_text(json.dumps(self.pruned))
        except Exception:  # noqa: BLE001
            pass
        return self.port.close()


def _disk_refusal():
    import shutil
    import scale001_m4r1_driver as DRV
    free = shutil.disk_usage(DRV.OUT).free / 1e9
    if DRV.footprint_gb() + PEAK_GB > PROJECT_CEILING_GB or free - PEAK_GB < DISK_MARGIN_GB:
        return f"disk guard: footprint {DRV.footprint_gb():.2f} GB (+{PEAK_GB}) vs {PROJECT_CEILING_GB} GB ceiling, free {free:.1f} GB vs {DISK_MARGIN_GB} GB margin; no further scores"
    return None


_DEAD = []                                                        # set when a simulator could not be stopped: no further scores


def score(program, label):
    import scale001_m4_simguard as SG
    import scale001_m4r1_scorer as SCR
    import scale001_m4r1_driver as DRV
    if _DEAD:
        return {"result": None, "detail": f"simulator cleanup failed earlier ({_DEAD[0]}); no further scores"}
    try:                                                          # every guard fails closed
        if _scored_h() + WORST_SCORE_H > GPU_CAP_H:
            return {"result": None, "detail": f"GPU allowance for acquisition scoring reached ({GPU_CAP_H} h); no further scores"}
        why = _disk_refusal() or SG.busy()
    except Exception as e:  # noqa: BLE001
        why = f"resource guard could not be evaluated ({type(e).__name__}: {e}); refusing (fail closed)"
    if why:
        return {"result": None, "detail": why}
    items = json.loads(ITEMS.read_text())["items"]
    port = SCR.ScenePort(label, "acquisition_score")
    closed = []
    real_close = port.close
    port.close = lambda: closed.append(1) or real_close()        # the scorer and Compact close through this
    try:
        res = SCR.score(program, items, label, kind="acquisition_score", port=Compact(port))
        out = {"result": {k: v for k, v in res.items() if k != "per_item"}, "detail": ""}
    except BaseException as e:  # noqa: BLE001
        out = {"result": None, "detail": f"{type(e).__name__}: {e}"[-600:]}
    finally:
        if not closed:                                            # never left open: close = stop + GPU ledger entry
            try:
                port.close()
            except Exception:  # noqa: BLE001
                DRV.ledger_add(f"scorer_{label}", round(time.time() - port.t0, 1), "acquisition_score", note="booked by tool-host cleanup")
        if not SG.ensure_removed(port.name):
            _DEAD.append(port.name)
            out = {"result": None, "detail": f"simulator {port.name} could not be stopped; no further scores"}
    return out


OPS = {"bounds": lambda m: {"bounds": TH.RT.BOUNDS}, "run_python": lambda m: TH.run_python(m["code"]),
       "check": lambda m: {"result": TH.check(m["program"], m["case"], m["work"])}, "score": lambda m: score(m["program"], m["label"])}

if __name__ == "__main__":
    assert not any(k.startswith("ANTHROPIC") for k in os.environ), "the tool host must not hold API credentials"
    for line in sys.stdin:
        m = json.loads(line)
        t = time.time()
        try:
            r = OPS[m["op"]](m)
        except Exception as e:  # noqa: BLE001
            r = {"host_error": f"{type(e).__name__}: {e}"[-600:]}
        TH.OUT.write(json.dumps({**r, "host_s": round(time.time() - t, 2)}, default=str) + "\n")
