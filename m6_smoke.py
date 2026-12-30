#!/usr/bin/env python3
"""SCALE001-M6 engineering smoke test of the real watchdog path (user instruction of 2026-12-08). Bounded: at most 3
simulator starts (the driver's stage ceiling, a scene-build restart included), 0.25 GPU-h with startup and cleanup
(the driver's ledger), $0, no model call, no credential, no scientific acquisition. ONE practice item.

  1. collect      the normal input recording of one item; during it, ONE read-only `camera` request to the episode
                  server (the renderer's camera configuration), no extra start
  2. short score  a score of the reference hold program whose server deadline is set SHORT_SERVER_S after its start
                  (a hold to the last step takes 155-232 s): the driver's real watchdog must kill the server, the
                  host must classify the episode as an infrastructure error in the trusted record
  3. normal score the same program with the normal deadline: the simulator must be available again and score

After every run, before the next: every reservation settled, no cloth process left, the registration released, nothing
busy, the charge within the ceiling. Any failure stops the test there (no further start).
Run with the policy environment (numpy), driver stage SCALE001-M6-SMOKE, after the authorization record is written:
  M6_DRIVER_STAGE=SCALE001-M6-SMOKE ../external/scale001/policy-venv/bin/python m6_smoke.py run
then archive the authorization: M6_DRIVER_STAGE=SCALE001-M6-SMOKE .venv/bin/python m6_r2.py close"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGE = "SCALE001-M6-SMOKE"
SHORT_SERVER_S = 75                     # the short score's server life: > m6_r2.MIN_SERVER_S (60), < a hold episode (155 s)
# The reference hold program of m6_a0.HOLD_REFERENCE (sends no command; the host holds the start posture to the last step).
HOLD = '''class RecoveryCapability:
    """Reference only: sends no command and ends at once; the host holds the start posture to the last step."""
    def reset(self, instruction, history):
        pass
    def step(self, observation, remaining_budget):
        return {"actions": None, "status": "failed", "evidence": "reference: no motion"}
'''


def verify(DRV, after):
    """The isolation and accounting state after one run. Returns the list of problems (empty: continue)."""
    rows = DRV.ledger()
    res = {r["id"] for r in rows if r["event"] == "reserve"}
    settled = {r["id"] for r in rows if r["event"] == "settle"}
    st = {"after": after, "reservations": len(res), "unsettled": sorted(res - settled), "charged_s": round(DRV.R1.charged_s(rows), 1), "ceiling_s": DRV.GPU_H_CEILING * 3600,
          "registration": DRV.G.registration(), "cloth_processes": DRV.G.cloth_processes(), "busy": DRV.G.busy(), "gpu_apps": DRV.R1._gpu_apps(), "gpu_used_mb": DRV.R1._gpu_used()}
    st["problems"] = [k for k, bad in (("unsettled reservation", st["unsettled"]), ("registration left", st["registration"]), ("cloth process left", st["cloth_processes"]),
                                       ("simulator busy", st["busy"]), ("over the GPU ceiling", st["charged_s"] > st["ceiling_s"])) if bad]
    return st


def run():
    if os.environ.get("M6_DRIVER_STAGE") != STAGE:
        raise SystemExit(f"set M6_DRIVER_STAGE={STAGE}")
    assert not any(w in k.upper() for k in os.environ for w in ("ANTHROPIC", "API_KEY", "TOKEN", "SECRET", "QWEN", "DASHSCOPE")), "the smoke test must not hold credentials"
    sys.path.insert(0, str(ROOT))
    import m6_r2 as DRV
    a = DRV.authorization()                                     # refuses without the smoke record
    run_id = a["run"]
    base = DRV.out_dir(run_id) / "host"
    if base.exists():
        raise SystemExit(f"{base} exists: a smoke run is never repeated into the same directory")
    os.environ.update(M6_CLOTH_PARTITION="acquisition_practice", M6_CLOTH_LABEL="smoke", M6_CLOTH_EPISODE="official",
                      M6_CLOTH_RECORDS=str(base / "records"), M6_CLOTH_EVIDENCE=str(base / "evidence"), M6_CLOTH_TRACES=str(base / "traces"))
    import m6_cloth_host as H
    proto, its = H._items()
    item = next(iter(its))
    H._items = lambda: (proto, {item: its[item]})               # ONE item: one simulator start per operation
    prog = base / "prog" / "hold_capability.py"
    prog.parent.mkdir(parents=True)
    prog.write_text(HOLD)
    out = {"stage": STAGE, "run": run_id, "item": item, "short_server_s": SHORT_SERVER_S, "gpu_used_mb_before": DRV.R1._gpu_used(), "storage_before": DRV.G.storage(0.0), "runs": [], "checks": []}
    dst = DRV.out_dir(run_id) / "smoke_result.json"

    def save():
        dst.write_text(json.dumps(out, indent=1, default=str) + "\n")

    def step(name, fn):
        t = time.time()
        try:
            r = {"name": name, "ok": True, "result": fn()}
        except Exception as e:  # noqa: BLE001
            r = {"name": name, "ok": False, "error": f"{type(e).__name__}: {e}"[:600]}
        r["wall_s"] = round(time.time() - t, 1)
        out["runs"].append(r)
        out["checks"].append(verify(DRV, name))
        save()
        sys.stderr.write(f"[smoke] {name}: ok={r['ok']} wall={r['wall_s']} s problems={out['checks'][-1]['problems']}\n")
        if out["checks"][-1]["problems"]:
            out["stopped"] = f"isolation or accounting failed after {name}: {out['checks'][-1]['problems']}"
            save()
            raise SystemExit(out["stopped"])
        return r

    # 1. normal collection, with one read-only camera request inside the same server
    camera, orig_observe = {}, H.OfficialEpisode.observe

    def observe_and_camera(self):
        o = orig_observe(self)
        if not camera:
            try:
                camera.update(self._ask({"op": "camera"}))
            except Exception as e:  # noqa: BLE001  (the inspection never changes the collection)
                camera["error"] = f"{type(e).__name__}: {e}"[:300]
        return o
    H.OfficialEpisode.observe = observe_and_camera
    try:
        step("1_collect", lambda: H.collect(deadline=time.monotonic() + DRV.episode_bound_s("collect") + 5))
    finally:
        H.OfficialEpisode.observe = orig_observe
    (DRV.out_dir(run_id) / "camera_config.json").write_text(json.dumps(camera, indent=1) + "\n")

    # 2. a deliberately short server deadline: the real watchdog must stop the hold
    orig_sd = DRV.server_deadline
    DRV.server_deadline = lambda op_deadline, kind, now=None: time.monotonic() + SHORT_SERVER_S
    try:
        step("2_short_deadline_score", lambda: H.score(str(prog), f"smoke_short_{run_id}", deadline=time.monotonic() + DRV.episode_bound_s("score") + 5))
    finally:
        DRV.server_deadline = orig_sd

    # 3. the normal score: the simulator is available again
    step("3_normal_score", lambda: H.score(str(prog), f"smoke_normal_{run_id}", deadline=time.monotonic() + DRV.episode_bound_s("score") + 5))
    out["gpu_used_mb_after"], out["storage_after"] = DRV.R1._gpu_used(), DRV.G.storage(0.0)
    save()
    return out


if __name__ == "__main__":
    if sys.argv[1:] != ["run"]:
        sys.exit(__doc__)
    r = run()
    sys.stderr.write(json.dumps({"runs": [{k: x[k] for k in ("name", "ok", "wall_s")} for x in r["runs"]], "final": r["checks"][-1]}, indent=1, default=str) + "\n")
