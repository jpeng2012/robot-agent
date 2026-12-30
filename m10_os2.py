#!/usr/bin/env python3
"""SCALE001-M10 object state, OS2: ONE active-verification launch (PREPARED 2026-12-15, turn 131; CPU-tested only, never run).
TRUSTED SIDE. Protocol: docs/scale001/m10/ddce/object_state/os2/PROTOCOL.md. Not authorized: `run` refuses without the user's record.

Question: does one bounded release-and-observe action make the microwave door visible to the frozen OS1 estimator without
moving the door? Nothing here is new infrastructure; each piece is an existing one, used unchanged:
  panel, plans   the 12 scoring situations, recorded prefixes and plans of m10_mw2_panel / m10_ts2_score (as the K1 score launches)
  calling        rule m10ts/1 through m10_ts2_client (a call at every multiple of 100 steps, at most 6 calls, 2 that move the robot)
  program        os2/os2_look.py composed over the stored stacking program by m7_library_execution (the user's grant, exact)
  launch         m10_mw2_panel.launch -> m10_ts3_launch.run_process (simulator guard, disk guard, atomic label, GPU ledger, teardown)
  motion checks  scale001_m3_runtime.validate_chunk inside the unchanged runtime: a rejected chunk ends the call, no retry
  estimator      the frozen OS1 files, hashes checked before the launch and by the offline scoring script (os2/os2_score.py)

  .venv/bin/python m10_os2.py manifest | grant | check | resources     CPU, nothing is launched
  .venv/bin/python m10_os2.py run                                      the one launch; refuses unless authorized"""
import hashlib
import json
import sys
import time
from pathlib import Path

import m10_library as ML
import m10_mw2_panel as MP
import m10_ts2_score as SC
import m7_capability_record as CR
import m7_library_access as ACC
import m7_library_execution as LX
import scale001_m3_coder as M3

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/ddce/object_state/os2"
OS1 = DOCS.parent / "os1"
DATA = MP.EXT / "out/m10os2"
EXPERIMENT, LABEL, KIND = "m10_os2", "os2_look1", "os2_active_verification"
ADAPTER, PROGRAM = DOCS / "os2_look.py", DATA / "program/os2_look.py"
PROTOCOL, CRITERIA, AUTH, MANIFEST = DOCS / "PROTOCOL.md", DOCS / "protocol.json", DOCS / "os2_authorization.json", DOCS / "manifest_os2.json"
LEDGER, CLAIM, RECORD = DATA / "gpu_ledger.jsonl", DATA / "os2.claim", DATA / "run.json"
LIBRARY_IDS = ("cap_90284a70d9c9",)                                # the stored stacking program, version 4 (its bounded look)
N = 12
TEARDOWN_S = 360                                                   # m10_ts3_launch.TEARDOWN_RESERVE_S, kept inside the cap
CAPS = {"launches": 1, "episodes": N, "gpu_s_cap": MP.worst_s(N) + TEARDOWN_S, "api_usd": 0, "model_requests": 0, "extra_storage_gb": 0.10,
        "retries": 0, "simulation_only": True, "held_out": False, "training": False, "downloads": 0}
MODULES = ["m10_os2.py", "m10_mw2_panel.py", "m10_mw_e0.py", "m10_ts2_panel.py", "m10_ts2_score.py", "m10_ts3_launch.py", "m10_ts3_client.py", "m10_ts2_client.py",
           "m10_ts_client.py", "m10_ts_s1.py", "scale001_eval_recorder_m10ho.py", "scale001_eval_recorder_m4rc_e2e.py", "scale001_eval_recorder_m4rc.py",
           "scale001_eval_recorder_m4.py", "m10_ho_calling.py", "scale001_m4rc_v1_driver.py", "scale001_m4r1_driver.py", "scale001_m4_simguard.py",
           "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "scale001_m3_kin.py", "m7_library_execution.py", "m7_library_access.py", "m10_library.py"]
SCORING = ["os2_score.py"]                                         # frozen with the protocol; run after the launch, CPU only


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def library():
    return ACC.Library(ML.load())


def grant_proposal():
    """What the user's authorization would have to carry for the stored program, exactly. A proposal, not a grant."""
    lib = library()
    return {"authorized": "<the user's decision>", "authorized_by": "<the user>", "scope": LX.SCOPE, "experiment": EXPERIMENT,
            "programs": {pid: CR.value(lib.records[pid], "implementation_sha256") for pid in LIBRARY_IDS}}


def grant_refusal(grant):
    why = LX.grant_refusal(grant, EXPERIMENT)
    return why or (None if grant["programs"] == grant_proposal()["programs"] else "the library grant is not the frozen one-program grant")


def composed(grant):
    """(text, record): the stored program byte for byte, then the adapter (m7_library_execution.compose, unchanged)."""
    return LX.compose(ADAPTER.read_text(), grant, EXPERIMENT, M3.static_check, library=library())


def composed_sha256():
    """Hash of the file the launch would run. The text does not depend on who grants it, so it is computed here with the
    proposal's program map held in memory; nothing is written and no grant exists."""
    return LX.sha(composed({**grant_proposal(), "authorized": True, "authorized_by": "hash computation only, not the user's grant"})[0])


def plan():
    return SC.plans(MP.scoring_items(), "F", MP.PREFIX, PROGRAM)


def os1_refusals():
    """The frozen OS1 estimator files against their committed hashes."""
    want = dict(reversed(x.split()) for x in (OS1 / "frozen.sha256").read_text().splitlines() if x.strip())
    return [f"{f} differs from the frozen OS1 hash" for f, h in want.items() if sha(OS1 / f) != h]


def manifest():
    files = [ADAPTER, PROTOCOL, CRITERIA, *(DOCS / f for f in SCORING), OS1 / "frozen.sha256", MP.LAUNCHER, MP.E.INSTR, MP.SELECTION]
    data = {"items.json": MP.ITEMS, "baseline.json": MP.BASE, **{f"prefix/{i['opaque']}.jsonl": MP.PREFIX / f"{i['opaque']}.jsonl" for i in MP.scoring_items()}}
    return json.loads(json.dumps({
        "stage": EXPERIMENT, "label": LABEL, "task": MP.TASK, "caps": CAPS, "situations": [i["opaque"] for i in MP.scoring_items()],
        "calling": {"rule": "m10ts/1", "replay_until": SC.T, "budget_after_trigger": SC.BUDGET}, "library_grant": grant_proposal()["programs"],
        "composed_program_sha256": composed_sha256(), "modules_sha256": {m: sha(ROOT / m) for m in MODULES},
        "files_sha256": {str(Path(p).relative_to(ROOT)): sha(p) if Path(p).exists() else "missing" for p in files},
        "data_sha256": {k: sha(p) if p.exists() else "missing" for k, p in data.items()}}))


def manifest_text():
    return json.dumps(manifest(), indent=1) + "\n"                 # the committed file manifest_os2.json, byte for byte


def manifest_sha256():
    """The binding of an authorization: the SHA-256 of the committed manifest file, recomputed from the live files."""
    return LX.sha(manifest_text())


def traces():
    t = {"claim": CLAIM, "run record": RECORD, "launch folder": MP.RUNS / LABEL, "GPU ledger": LEDGER}
    return [k for k, p in t.items() if p.exists()]


def launch_refusal():
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no OS2 authorization from the user"
    if a.get("stage") != EXPERIMENT or a.get("run") != LABEL:
        return "the authorization record is not this launch's"
    if not (MANIFEST.exists() and a.get("manifest_sha256") == manifest_sha256() == sha(MANIFEST)) or a.get("manifest") != manifest():
        return "the authorization is for different files or limits"
    why = grant_refusal(a.get("library_execution"))
    if why:
        return why
    if traces():
        return "OS2 has already run; it runs once"
    if sha(MP.LAUNCHER) != MP.LAUNCHER_SHA256:
        return "the frozen launcher differs from its hash"
    return "; ".join(os1_refusals()) or None


def launch():
    """ONE launch, $0. Order: authorization bound to the manifest, GPU libraries, simulator and disk guards, THEN the atomic
    run-once claim (a guard refusal does not use the run up), the composed program, the launch. No retry."""
    import m10_ts3_launch as LA
    import scale001_m4_simguard as SG
    why = launch_refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    auth = json.loads(AUTH.read_text())
    lib = MP.E.libraries()
    V = MP.configure(PROGRAM, LEDGER, CAPS["gpu_s_cap"])
    why = (None if lib["generator_match"] and lib["simulator_match"] else f"GPU libraries: {lib}") or SG.busy() or V._disk_refusal()
    if why:
        sys.exit(f"pre-launch check failed: {why}; nothing was run and the run is not used up")
    DATA.mkdir(parents=True, exist_ok=True)
    if not LA.claim(CLAIM):
        sys.exit("OS2 has already been claimed; it runs once; nothing was run")
    text, uses = composed(auth["library_execution"])
    PROGRAM.parent.mkdir(parents=True, exist_ok=True)
    PROGRAM.write_text(text)
    rec = {"label": LABEL, "phase": "intent", "t_intent_wall": time.time(), "manifest_sha256": manifest_sha256(), "program_sha256": sha(PROGRAM), "library_uses": uses}
    RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    if rec["program_sha256"] != auth["manifest"]["composed_program_sha256"]:
        rec.update(phase="refused", why="the composed program is not the authorized one")
    else:
        wall, rc, cl = MP.launch(LABEL, plan(), LEDGER, CAPS["gpu_s_cap"], KIND, CLAIM)
        rec.update(phase="ended", wall_s=wall, rc=rc, cleanup=cl, t_end_wall=time.time())
    RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def resources():
    """Measured now (CPU): what the one launch needs against what the guards will ask at its start."""
    import shutil
    import scale001_m4r1_driver as DRV
    import scale001_m4rc_v1_driver as V
    fp, free = DRV.footprint_gb(), shutil.disk_usage(DRV.OUT).free / 1e9
    return {"gpu_s_cap": CAPS["gpu_s_cap"], "gpu_s_worst_launch": MP.worst_s(N), "teardown_reserve_s": TEARDOWN_S, "footprint_gb": round(fp, 4), "free_gb": round(free, 3),
            "guard": {"footprint_plus_gb": V.DISK_PEAK_GB, "ceiling_gb": 45.0, "free_minus_gb": V.DISK_PEAK_GB, "free_floor_gb": 20.0},
            "admitted_now": fp + V.DISK_PEAK_GB <= 45.0 and free - V.DISK_PEAK_GB >= 20.0,
            "room_gb": {"footprint": round(45.0 - V.DISK_PEAK_GB - fp, 4), "free_disk": round(free - V.DISK_PEAK_GB - 20.0, 3)}}


def check():
    return {"manifest_sha256": manifest_sha256(), "composed_program_sha256": composed_sha256(), "os1_frozen": os1_refusals() or "verified",
            "situations": len(plan()), "launch_refusal": launch_refusal(), "traces": traces(), "caps": CAPS}


if __name__ == "__main__":
    f = {"manifest": manifest, "grant": grant_proposal, "check": check, "resources": resources, "run": launch}.get((sys.argv[1:] or [""])[0])
    r = f() if f else __doc__
    print(r if isinstance(r, str) else json.dumps(r, indent=1, default=str))
