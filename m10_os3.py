#!/usr/bin/env python3
"""SCALE001-M10 object state, OS3: ONE controlled door-angle render launch (PREPARED 2026-12-15, turn 134; CPU-tested only, never run).
TRUSTED SIDE. Protocol: docs/scale001/m10/ddce/object_state/os3/PROTOCOL.md. Not authorized: `run` refuses without the user's record.

Question: can calibrated RGB geometry estimate the microwave door state under controlled, unobstructed observation? The launch
only renders: 20 development scenes x (1 reference + 13 door angles) = 280 resets, robot at its start pose, no policy. The
estimator is calibrated and evaluated offline afterwards (os3/os3_score.py), on scene-disjoint partitions.

Existing pieces, used unchanged: the frozen M3 server (inside scale001_serve_os3.py), the privileged recorder and sidecar, the
frozen instruction manifest of E0 (all 20 development seeds), m10_ts3_launch.run_process (simulator guard, disk guard, atomic
label, GPU ledger, teardown), E0's driver configuration and GPU-library check. New: the server variant (door setting), the render
client (no policy), the launcher copy (run_os3.sh), this module, the estimator and the scorer.

  .venv/bin/python m10_os3.py manifest | schedule | check | resources     CPU, nothing is launched
  .venv/bin/python m10_os3.py run                                         the one launch; refuses unless authorized"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/ddce/object_state/os3"
OS1 = DOCS.parent / "os1"
EXT = ROOT.parent / "external/scale001"
DATA = EXT / "out/m10os3"
RUNS = EXT / "out/m4r1"
EXPERIMENT, LABEL, KIND, TASK = "m10_os3", "os3_render1", "os3_controlled_renders", "open_microwave"
LAUNCHER, SERVER, CLIENT = DOCS / "run_os3.sh", ROOT / "scale001_serve_os3.py", ROOT / "m10_os3_client.py"
PROTOCOL, CRITERIA, AUTH, MANIFEST = DOCS / "PROTOCOL.md", DOCS / "protocol.json", DOCS / "os3_authorization.json", DOCS / "manifest_os3.json"
LEDGER, CLAIM, RECORD = DATA / "gpu_ledger.jsonl", DATA / "os3.claim", DATA / "run.json"
E0_MODELS = ROOT / "docs/scale001/m10/external_skills/e0/E0_RESULTS.md"     # the microwave variant of each development seed (trusted, committed)

SEEDS = list(range(15000, 15020))                                           # development seeds only; held-out 15100-15139 never
MODELS = {"7167": [15000, 15001, 15002, 15003, 15010, 15011, 15013, 15015, 15017, 15018, 15019],
          "7310": [15004, 15005, 15006, 15007, 15008, 15009, 15012, 15014, 15016]}
N_CAL_PER_MODEL = 3
ANGLES = [0.0, 0.05, 0.08, 0.12, 0.15, 0.30, 0.50, 0.70, 0.86, 0.90, 0.96, 1.00, 1.30]   # rad; 0.10 and 0.93 are the class boundaries
TEARDOWN_S = 360                                                            # m10_ts3_launch.TEARDOWN_RESERVE_S, inside the cap
CAPS = {"launches": 1, "resets": len(SEEDS) * (1 + len(ANGLES)), "gpu_s_cap": 1200, "wall_clock_min": 20, "client_timeout_s": 780, "extra_storage_gb": 0.05,
        "artifact_limit_mb": 1.0, "api_usd": 0, "model_requests": 0, "policy": None, "retries": 0, "simulation_only": True, "held_out": False, "training": False,
        "downloads": 0}
MODULES = ["m10_os3.py", "scale001_serve_os3.py", "m10_os3_client.py", "scale001_serve_m3.py", "scale001_priv_recorder_b2b.py", "scale001_m3_sidecar.py",
           "m10_ts3_launch.py", "m10_mw_e0.py", "scale001_m4rc_v1_driver.py", "scale001_m4r1_driver.py", "scale001_m4_simguard.py", "scale001_m3_kin.py"]
OFFLINE = ["os3_geo.py", "os3_score.py", "os3_selftest.py"]                 # estimator and scorer, frozen with the protocol; CPU after the launch


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def model_of(seed):
    return next(m for m, s in MODELS.items() if seed in s)


def split():
    """Fixed hash rule: per model, seeds in ascending SHA-256 of "m10os3|<seed>"; the first three are calibration, the rest evaluation."""
    cal = []
    for m in sorted(MODELS):
        cal += sorted(MODELS[m], key=lambda s: hashlib.sha256(f"m10os3|{s}".encode()).hexdigest())[:N_CAL_PER_MODEL]
    return {"cal": sorted(cal), "eval": sorted(s for s in SEEDS if s not in cal)}


def schedule():
    """The ordered rows the server consumes: per seed (ascending) one reference row, then the 13 angles ascending."""
    part = {s: k for k, v in split().items() for s in v}
    rows = []
    for s in SEEDS:
        for a in [None] + ANGLES:
            rows.append({"row": len(rows), "env_seed": s, "partition": part[s], "role": "reference" if a is None else "angle", "door_qpos": a, "model": model_of(s)})
    return rows


def manifest():
    files = [LAUNCHER, PROTOCOL, CRITERIA, OS1 / "frozen.sha256", E0_MODELS, ROOT / "docs/scale001/m10/external_skills/e0/instructions_mw_e0.json",
             ROOT / "docs/scale001/m10/turn_switch/s3/run_ts3r3.sh", *(DOCS / f for f in OFFLINE)]
    return json.loads(json.dumps({
        "stage": EXPERIMENT, "label": LABEL, "task": TASK, "caps": CAPS, "split": split(), "angles": ANGLES, "models": MODELS,
        "schedule_sha256": hashlib.sha256(json.dumps(schedule(), sort_keys=True).encode()).hexdigest(),
        "modules_sha256": {m: sha(ROOT / m) for m in MODULES},
        "files_sha256": {str(Path(p).relative_to(ROOT)): sha(p) if Path(p).exists() else "missing" for p in files}}))


def manifest_text():
    return json.dumps(manifest(), indent=1) + "\n"                           # the committed file manifest_os3.json, byte for byte


def manifest_sha256():
    return hashlib.sha256(manifest_text().encode()).hexdigest()


def traces():
    t = {"claim": CLAIM, "run record": RECORD, "launch folder": RUNS / LABEL, "GPU ledger": LEDGER}
    return [k for k, p in t.items() if p.exists()]


def os1_refusals():
    want = dict(reversed(x.split()) for x in (OS1 / "frozen.sha256").read_text().splitlines() if x.strip())
    return [f"{f} differs from the frozen OS1 hash" for f, h in want.items() if sha(OS1 / f) != h]


def launch_refusal():
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no OS3 authorization from the user"
    if a.get("stage") != EXPERIMENT or a.get("run") != LABEL:
        return "the authorization record is not this launch's"
    if not (MANIFEST.exists() and a.get("manifest_sha256") == manifest_sha256() == sha(MANIFEST)) or a.get("manifest") != manifest():
        return "the authorization is for different files or limits"
    if traces():
        return "OS3 has already run; it runs once"
    return "; ".join(os1_refusals()) or None


def configure():
    """E0's validated driver configuration (task, instructions, GPU route), with this launch's launcher, ledger and cap."""
    import m10_mw_e0 as E
    V = E.configure()
    V.LAUNCHER = str(LAUNCHER)
    V.LEDGER = V.DRV.LEDGER = str(LEDGER)
    V.CAP_S = V.DRV.CAP_S = CAPS["gpu_s_cap"]
    return V


def launch():
    """ONE launch, $0. Order: authorization bound to the manifest, GPU libraries, simulator and disk guards, THEN the atomic
    run-once claim (a guard refusal does not use the run up), the launch. No retry."""
    import m10_mw_e0 as E
    import m10_ts3_launch as LA
    import scale001_m4_simguard as SG
    why = launch_refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    lib = E.libraries()
    V = configure()
    why = (None if lib["generator_match"] and lib["simulator_match"] else f"GPU libraries: {lib}") or SG.busy() or V._disk_refusal()
    if why:
        sys.exit(f"pre-launch check failed: {why}; nothing was run and the run is not used up")
    DATA.mkdir(parents=True, exist_ok=True)
    if not LA.claim(CLAIM):
        sys.exit("OS3 has already been claimed; it runs once; nothing was run")
    rec = {"label": LABEL, "phase": "intent", "t_intent_wall": time.time(), "manifest_sha256": manifest_sha256()}
    RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    r = LA.run_process(V, LABEL, schedule(), CAPS["gpu_s_cap"] - TEARDOWN_S, KIND, claim=CLAIM)
    rec.update(phase="refused", why=r["refused"]) if "refused" in r else rec.update(phase="ended", wall_s=r["wall_s"], rc=r["rc"], cleanup=r["cleanup"], t_end_wall=time.time())
    RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def resources():
    """Measured now (CPU): the launch's needs against what the guards will ask at its start."""
    import shutil
    import scale001_m4r1_driver as DRV
    import scale001_m4rc_v1_driver as V
    fp, free = DRV.footprint_gb(), shutil.disk_usage(DRV.OUT).free / 1e9
    return {"caps": CAPS, "footprint_gb": round(fp, 4), "free_gb": round(free, 3),
            "guard": {"footprint_plus_gb": V.DISK_PEAK_GB, "ceiling_gb": 45.0, "free_minus_gb": V.DISK_PEAK_GB, "free_floor_gb": 20.0},
            "admitted_now": fp + V.DISK_PEAK_GB <= 45.0 and free - V.DISK_PEAK_GB >= 20.0,
            "room_gb": {"footprint": round(45.0 - V.DISK_PEAK_GB - fp, 4), "free_disk": round(free - V.DISK_PEAK_GB - 20.0, 3)}}


def check():
    return {"manifest_sha256": manifest_sha256(), "os1_frozen": os1_refusals() or "verified", "rows": len(schedule()), "split": split(),
            "launch_refusal": launch_refusal(), "traces": traces(), "caps": CAPS}


if __name__ == "__main__":
    f = {"manifest": manifest, "schedule": schedule, "check": check, "resources": resources, "run": launch}.get((sys.argv[1:] or [""])[0])
    r = f() if f else __doc__
    print(r if isinstance(r, str) else json.dumps(r, indent=1, default=str))
