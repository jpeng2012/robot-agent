#!/usr/bin/env python3
"""SCALE001-M10 block handover, Stage 1: rebuild the recorded situations in the simulator. PREPARED 2026-12-11, NOT AUTHORIZED.
Two simulator launches at most, 0.8 GPU-hours at most, no model call. TRUSTED SIDE; policy-venv. Protocol: docs/scale001/m10/handover/.

  policy-venv/bin/python -B m10_ho_stage1.py manifest      what an authorization must repeat
  policy-venv/bin/python -B m10_ho_stage1.py run           launch 1: a program that does nothing, in all situations (which can be rebuilt; what the robot sees)
                                                           launch 2: the policy's own recorded actions after the trigger, replayed by the TRUSTED harness
                                                           straight to the rebuilt scene (does it move as recorded). Not a program: these
                                                           actions ran in the recorded episodes; many break the limits set for programs
                                                           (gripper values up to 1.009, arm steps over 0.25 rad), so the program path would
                                                           refuse them
  policy-venv/bin/python -B m10_ho_stage1.py finish        no simulator: keep what was rebuilt, complete the agent's files, report

Reused: scale001_m4r1_toolhost.score (scorer, GPU, disk and one-simulator guards, cleanup) through m10_ho_score.install, its
scene port for the replay, the GPU libraries of m10_e2e_stage1_launch, the leak check of m10_ho_data.

THE RULES (frozen). A situation is kept if its reconstruction is valid in both launches and, where the replay ran at least
MIN_REPLAY steps, the block after the replayed actions is within FIT_M of where the recording had it at the same step and on
the same side of 60 degrees of tilt (lying or not). A dropped situation is not replaced. Stop and report, without Stage 2, if
fewer than 6 situations from failed episodes, from at least 3 scenes, or fewer than 3 from completed episodes are kept.
A launch that fails is not repeated."""
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_ho_data as D  # noqa: E402

DOCS = ROOT / "docs/scale001/m10/handover"
DATA = ROOT.parent / "external/scale001/out/m10ho"
AUTH, LEDGER, WORK = DOCS / "m10ho_stage1_authorization.json", DATA / "gpu_ledger_stage1.jsonl", DATA / "stage1"
ABSTAIN = ROOT / "docs/scale001/m4r1/fixtures/abstain.py"
LABELS = ("ho_s1_nothing", "ho_s1_replay")
CAPS = {"launches": 2, "gpu_h": 0.8, "api_usd": 0, "model_requests": 0, "training": False, "downloads": 0}
NEED, MIN_REPLAY, FIT_M, REPLAY_WORST_S = {"fallen": 6, "scenes": 3, "completed": 3}, 10, 0.03, 0.3 * 3600


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def items():
    return json.loads((DATA / "trusted/items.json").read_text())["items"]


def manifest():
    mods = ["m10_ho_stage1.py", "m10_ho_data.py", "m10_ho_score.py", "m10_ho_scenes.py", "m10_e2e_stage1_launch.py", "scale001_m4r1_toolhost.py", "scale001_m4r1_scorer.py", "scale001_m4r1_scenes.py",
            "scale001_m4r1_driver.py", "scale001_m4_simguard.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "scale001_m3_sidecar.py", "scale001_m4r0_scenarios.py", "src/robot_agent/code_sandbox.py"]
    return {"stage": "ho_stage1", "caps": CAPS, "labels": list(LABELS), "modules_sha256": {m: sha(ROOT / m) for m in mods}, "programs_sha256": [sha(ABSTAIN)],
            "partition_sha256": sha(DATA / "trusted/partition.json"), "items_sha256": sha(DATA / "trusted/items.json")}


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


def run():
    why = refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    import m10_ho_score as HS
    HS.install()
    import m10_e2e_stage1_launch  # noqa: F401  (the GPU libraries of the loaded driver; nothing else of it is used)
    import scale001_m4_simguard as SG
    import scale001_m4r1_driver as DRV
    DRV.LEDGER, DRV.CAP_S = str(LEDGER), CAPS["gpu_h"] * 3600
    HS.SCR.ScenePort.__call__ = HS.observed
    import scale001_m4r1_toolhost as T                              # from here on, prints go to stderr
    WORK.mkdir()
    T.ITEMS = WORK / "items_all.json"
    T.ITEMS.write_text(json.dumps({"items": items()}))
    log = {"end": "complete", "launches": []}
    try:
        T.GPU_CAP_H, T.WORST_SCORE_H = CAPS["gpu_h"], 0.3                # refused before a launch that could pass the cap
        r = T.score(str(ABSTAIN), LABELS[0])
        ok = r["result"] is not None and not r["result"]["harness_error"]
        log["launches"].append({"label": LABELS[0], "ok": ok, "detail": r["detail"] or (r["result"] or {}).get("harness_error")})
        if not ok:
            log["end"] = f"stopped: {LABELS[0]}"
            return log
        why = SG.busy() or T._disk_refusal() or ("GPU limit" if DRV.gpu_used_s() + REPLAY_WORST_S > DRV.CAP_S else None)
        if why:
            log["end"] = f"stopped before {LABELS[1]}: {why}"
            return log
        r = replay(T.Compact(HS.SCR.ScenePort(LABELS[1], "replay")), items())           # Compact: per situation only the last observation is kept
        log["launches"].append({"label": LABELS[1], "ok": r["error"] is None, "detail": r["error"]})
        if not SG.ensure_removed(f"scale001-m4r1-scn-{LABELS[1]}"):
            log["end"] = "simulator could not be stopped"
    finally:
        (WORK / "run.json").write_text(json.dumps(log, indent=1) + "\n")
    return log


def replay(port, its):
    """Launch 2 (trusted): per situation, rebuild it and send the recorded actions after the trigger to the scene in chunks of 50,
    then hold still for the scorer's HOLD steps. Rows have the scorer's field names that judge() reads."""
    import m10_ho_score as HS
    rows, err = [], None
    try:
        for i in its:
            c = port(op="construct", item={k: i[k] for k in ("id", "seed", "joint_cmd", "objects")})
            row = {"id": i["id"], "kind": i["kind"], "construct_valid": c["valid"], "settle_moved_m": c["settle_moved_m"], "pad_offset_m": c["pad_offset_m"], "steps_used": 0, "end": "invalid_construction"}
            if c["valid"]:
                a, state = i["replay"]["actions"], i["joint_cmd"]
                for k in range(0, len(a), 50):
                    s = port(op="step", actions=a[k:k + 50])
                    row["steps_used"], state = row["steps_used"] + len(a[k:k + 50]), s["state"]
                L = port(op="labels")
                port(op="step", actions=[list(state)] * HS.HOLD)
                L1 = port(op="labels")
                row.update(end="replayed", before_hold={"box": L["objects"]["box"]}, final={k: L1[k] for k in ("objects", "check_success", "tilt_deg", "touching", "grippers_open")})
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ("id", "construct_valid", "steps_used")}), flush=True)
    except RuntimeError as e:
        err = str(e)[:600]
    finally:
        wall = port.close()
    (port.dir / "score.json").write_text(json.dumps({"per_item": rows, "harness_error": err, "gpu_wall_s": wall}, indent=1, default=str))
    return {"error": err, "rows": len(rows)}


def tilted(pose):
    return D.tilt(pose[3:7]) > 60


def judge(i, a, b):
    """The frozen rule for one situation; a, b: its rows in the two launches."""
    if not (a and b and a["construct_valid"] and b["construct_valid"]):
        return False, "reconstruction not valid"
    n = b["steps_used"]
    want = i["replay"]["box_path"][n - 1] if n else None
    if n < MIN_REPLAY or want is None:
        return True, f"replay ran {n} steps ({b['end']}): kept on validity alone"
    got = b["before_hold"]["box"]
    err, same = math.dist(got[:3], want[:3]), tilted(got) == tilted(want)
    return err <= FIT_M and same, f"after {n} replayed steps ({b['end']}) the block is {err * 100:.1f} cm from the recording; tilt class {'same' if same else 'differs'}"


def finish(scorer=None):
    """The frozen rules, applied to what the launches wrote. scorer: the scorer's output directory (the tests pass their own)."""
    import scale001_m4r1_driver as DRV
    scorer = Path(scorer or f"{DRV.OUT}/scorer")
    got = {lab: {r["id"]: r for r in json.loads((scorer / lab / "score.json").read_text())["per_item"]} for lab in LABELS}
    its, out = items(), {"situations": {}}
    keep = []
    for i in its:
        ok, why = judge(i, got[LABELS[0]].get(i["id"]), got[LABELS[1]].get(i["id"]))
        out["situations"][i["opaque"]] = {"kind": i["item_kind"], "scene": i["seed"], "kept": ok, "why": why, "replay_end": (got[LABELS[1]].get(i["id"]) or {}).get("end"),
                                          "replay_check_success": ((got[LABELS[1]].get(i["id"]) or {}).get("final") or {}).get("check_success")}
        if ok:
            keep.append(i)
    WORK.mkdir(exist_ok=True)
    (WORK / "items_agent.json").write_text(json.dumps({"source_tag": "ho", "items": keep}))
    for i in its:
        d = DATA / "agent" / i["opaque"]
        if i not in keep:
            shutil.rmtree(d)
            continue
        src = scorer / LABELS[0] / "cap" / i["id"].replace("/", "_") / "obs"
        shutil.copyfile(src / "obs.npz", d / "trigger_obs.npz")         # exactly what reset() and the first step() received
        shutil.copyfile(src / "history.npz", d / "history.npz")
    f = DATA / "agent/index.json"
    idx = json.loads(f.read_text())
    idx["cases"] = [c for c in idx["cases"] if c["case"] in {i["opaque"] for i in keep}]
    f.write_text(json.dumps(idx, indent=1) + "\n")
    (WORK / "agent_files.json").write_text(json.dumps(D.D.file_hashes(DATA / "agent"), indent=1) + "\n")
    k = [i for i in keep if i["item_kind"] == "fallen"]
    out.update(kept={"fallen": len(k), "fallen_scenes": len({i["seed"] for i in k}), "completed": sum(i["item_kind"] == "completed" for i in keep)}, leaks=D.refusals(DATA))
    out["go_on"] = not out["leaks"] and out["kept"]["fallen"] >= NEED["fallen"] and out["kept"]["fallen_scenes"] >= NEED["scenes"] and out["kept"]["completed"] >= NEED["completed"]
    (WORK / "result.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    f = {"manifest": manifest, "run": run, "finish": finish}.get((sys.argv[1:] or [""])[0])
    print(json.dumps(f(), indent=1) if f else __doc__, file=sys.stderr if f is run else sys.stdout)
