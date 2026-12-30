#!/usr/bin/env python3
"""SCALE001-M10 end-to-end stacking experiment, Stage 1: rebuild the situations in the simulator. PROPOSED, NOT AUTHORIZED.
Three simulator launches at most, 1.2 GPU-hours at most, no model call. TRUSTED SIDE; policy-venv. Protocol: docs/scale001/m10/e2e/STAGE0.md.

  policy-venv/bin/python -B m10_e2e_stage1.py manifest      what an authorization must repeat
  policy-venv/bin/python -B m10_e2e_stage1.py run           launch 1: a program that does nothing, in all 48 situations (which can be rebuilt; what the robot sees)
                                                            launch 2: the stored program, unchanged, in all 48 (the baseline for Stages 2 and 3)
                                                            launch 3: the recoverability probe of M4-R1, where it applies (trusted diagnosis only)
  policy-venv/bin/python -B m10_e2e_stage1.py finish        no simulator: keep what was rebuilt, complete the agent's files, report

Reused: scale001_m4r1_toolhost.score (scorer, GPU, disk and one-simulator guards, cleanup), scale001_m4r1_driver.feasibility.

THE RULES (frozen). A situation is kept if the scorer calls its reconstruction valid and the stack stands there exactly if it
stood in the recording. The same rule for both sides; a dropped one is not replaced. Stop and report, without Stage 2, if on
either side the stored program, run again, leaves fewer than 5 broken stacks broken, or these come from fewer than 3 scenes.
A launch that fails is not repeated."""
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_e2e_data as D  # noqa: E402

DOCS = ROOT / "docs/scale001/m10/e2e"
DATA = ROOT.parent / "external/scale001/out/m10e2e"
AUTH, LEDGER, WORK = DOCS / "m10e2e_stage1_authorization.json", DATA / "gpu_ledger_stage1.jsonl", DATA / "stage1"
ABSTAIN, STORED = ROOT / "docs/scale001/m4r1/fixtures/abstain.py", ROOT / "docs/scale001/m4a1/session/selected/restore_block_stack_v3_1efe54cf8c5d.py"
LABELS = ("e2e_s1_nothing", "e2e_s1_stored", "e2e_s1_probe")
CAPS = {"launches": 3, "gpu_h": 1.2, "api_usd": 0, "model_requests": 0, "training": False, "downloads": 0}
NEED = {"broken_stacks": 5, "scenes": 3}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def manifest():
    mods = ["m10_e2e_stage1.py", "m10_e2e_data.py", "scale001_m4r1_toolhost.py", "scale001_m4r1_scorer.py", "scale001_m4r1_scenes.py", "scale001_m4r1_driver.py", "scale001_m4_simguard.py", "scale001_m3_runtime.py",
            "scale001_m3_cap_child.py", "scale001_m3_sidecar.py", "scale001_m4r0_scenarios.py", "src/robot_agent/code_sandbox.py"]
    return {"stage": "e2e_stage1", "caps": CAPS, "labels": list(LABELS), "modules_sha256": {m: sha(ROOT / m) for m in mods}, "programs_sha256": [sha(ABSTAIN), sha(STORED)], "partition_sha256": sha(DOCS / "partition.json"),
            "items_sha256": {s: sha(DATA / f"trusted/items_{s}.json") for s in D.SIDES}}


def refusal():
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no Stage 1 authorization from the user"
    if a.get("manifest") != manifest():
        return "the authorization is for different files or limits"
    if WORK.exists():
        return f"{WORK} exists; Stage 1 runs once"
    bad = D.refusals(DATA)
    return f"data check: {bad[:3]}" if bad else None


def items():
    return {s: json.loads((DATA / f"trusted/items_{s}.json").read_text())["items"] for s in D.SIDES}


def probe_applies(it):
    """The probe picks the middle block up and puts it on the bottom block: pointless where the stack stands or the stored program restored
    it, not possible with a block on either."""
    b = it["blocks"]
    on = lambda u, l: math.dist(b[u][:2], b[l][:2]) < 0.04 and b[u][2] > b[l][2] + 0.03  # noqa: E731
    return it["kind"] == "disrupted" and not it["archive"]["after"] and not any(on(u, l) for u in b for l in ("block1", "block2") if u != l)


def run():
    why = refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    import scale001_m4_simguard as SG
    import scale001_m4r1_driver as DRV
    DRV.LEDGER, DRV.CAP_S = str(LEDGER), CAPS["gpu_h"] * 3600
    import scale001_m4r1_toolhost as T                              # from here on, prints go to stderr
    WORK.mkdir()
    both = [i for v in items().values() for i in v]
    T.ITEMS = WORK / "items_all.json"
    T.ITEMS.write_text(json.dumps({"items": both}))
    log = {"end": "complete", "launches": []}
    try:
        for program, label, worst in ((ABSTAIN, LABELS[0], 0.3), (STORED, LABELS[1], 0.75)):
            T.GPU_CAP_H, T.WORST_SCORE_H = CAPS["gpu_h"], worst     # refused before a launch that could pass the cap
            r = T.score(str(program), label)
            ok = r["result"] is not None and not r["result"]["harness_error"]
            log["launches"].append({"label": label, "ok": ok, "detail": r["detail"] or (r["result"] or {}).get("harness_error")})
            if not ok:
                log["end"] = f"stopped: {label}"
                return log
        ids = [i["id"] for i in both if probe_applies(i)]
        allow = min(800, int((DRV.CAP_S - DRV.gpu_used_s()) / 1.5) - 5)     # the probe may run 1.5 times its allowance
        why = SG.busy() or T._disk_refusal() or ("too little GPU time left for the probe" if allow < 300 else None)
        if why:
            log["end"] = f"stopped: {why}"
            return log
        DRV.feasibility(str(T.ITEMS), ids, LABELS[2], [0], [15], allow)
        log["launches"].append({"label": LABELS[2], "ok": True, "situations": len(ids)})
    finally:
        (WORK / "run.json").write_text(json.dumps(log, indent=1) + "\n")
    return log


def finish(scorer=None):
    """The frozen rules, applied to what the launches wrote. scorer: the scorer's output directory (the tests pass their own)."""
    import scale001_m4r1_driver as DRV
    scorer = Path(scorer or f"{DRV.OUT}/scorer")
    got = {lab: {r["id"]: r for r in json.loads((scorer / lab / "score.json").read_text())["per_item"]} for lab in LABELS[:2]}
    out = {"dropped": {}, "sides": {}}
    for side, its in items().items():
        ok = lambda i: all((r := got[lab].get(i["id"])) and r["construct_valid"] and r.get("start_b2_on_b1") == (i["kind"] == "intact") for lab in LABELS[:2])  # noqa: E731
        keep = [i for i in its if ok(i)]
        out["dropped"][side] = [i["opaque"] for i in its if not ok(i)]
        left = [i for i in keep if i["kind"] == "disrupted" and got[LABELS[1]][i["id"]]["outcome"] != "restored"]
        out["sides"][side] = {"kept": len(keep), "standing": sum(i["kind"] == "intact" for i in keep), "left_broken_by_the_stored_program": len(left), "their_scenes": len({i["archive"]["scene"] for i in left}),
                              "stored_program": {i["opaque"]: {k: got[LABELS[1]][i["id"]].get(k) for k in ("outcome", "end", "steps_used", "moved_m")} for i in keep},
                              "differs_from_recording": sorted(i["opaque"] for i in keep if i["kind"] == "disrupted" and bool(i["archive"]["after"]) != (got[LABELS[1]][i["id"]]["outcome"] == "restored"))}
        (WORK / f"items_{side}.json").write_text(json.dumps({"source_tag": "e2e", "items": keep}))
        if side == "agent":
            for i in its:
                d = DATA / "agent" / i["opaque"]
                if i not in keep:
                    shutil.rmtree(d)
                    continue
                src = scorer / LABELS[0] / "cap" / i["id"].replace("/", "_") / "obs"
                shutil.copyfile(src / "obs.npz", d / "trigger_obs.npz")     # exactly what reset() and the first step() received
                shutil.copyfile(src / "history.npz", d / "history.npz")
            f = DATA / "agent/index.json"
            idx = json.loads(f.read_text())
            idx["cases"] = [c for c in idx["cases"] if c["case"] in {i["opaque"] for i in keep}]
            f.write_text(json.dumps(idx, indent=1) + "\n")
            (WORK / "agent_files.json").write_text(json.dumps(D.file_hashes(DATA / "agent"), indent=1) + "\n")
    out["leaks"] = D.refusals(DATA)
    out["go_on"] = not out["leaks"] and all(s["left_broken_by_the_stored_program"] >= NEED["broken_stacks"] and s["their_scenes"] >= NEED["scenes"] for s in out["sides"].values())
    (WORK / "result.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    f = {"manifest": manifest, "run": run, "finish": finish}.get((sys.argv[1:] or [""])[0])
    print(json.dumps(f(), indent=1) if f else __doc__, file=sys.stderr if f is run else sys.stdout)
