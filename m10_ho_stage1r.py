#!/usr/bin/env python3
"""SCALE001-M10 block handover, Stage 1R: rebuild the 17 recorded situations by RE-LIVING the recording (prefix replay).
PREPARED 2026-12-11 (turn 61), NOT AUTHORIZED. One simulator launch at most, 0.8 GPU-hours at most, no model call. TRUSTED SIDE;
policy-venv. Protocol: docs/scale001/m10/handover/STAGE1R.md. Stage 1 (m10_ho_stage1.py, out/m10ho) is left as it is.

  policy-venv/bin/python -B m10_ho_stage1r.py build <recordings root>   CPU: the 17 Stage 0 items plus, from the recordings,
                                                                         the recorded actions 1..T and the privileged record
                                                                         at T -> out/m10ho_r/trusted/items.json
  policy-venv/bin/python -B m10_ho_stage1r.py manifest                   what an authorization must repeat
  policy-venv/bin/python -B m10_ho_stage1r.py run                        the launch: per situation, reset the scene seed and
                                                                         replay the recorded actions up to the trigger (scene
                                                                         tool prefix mode), check it against the record at T
                                                                         (m10_ho_fidelity), then replay the next recorded
                                                                         actions (at most 100) and hold, as in Stage 1
  policy-venv/bin/python -B m10_ho_stage1r.py finish                     no simulator: the frozen rules -> result.json

THE RULES (frozen). Faithful = valid at the trigger (m10_ho_fidelity.at_trigger, and the pad where the recording had it) and
following the recording afterwards (m10_ho_fidelity.follows). No situation is dropped by choice or replaced. Stop and report,
without Stage 1C, unless at least 6 situations from failed episodes, from at least 3 scenes, at least 3 from completed
episodes, and at least 2 completed ones mid-handover (a gripper holds the block above the table: m10_ho_fidelity.mid_handover)
are faithful. A launch that fails is not repeated. The recorded actions go only to the scene tool's construct and, after the
trigger, to the trusted replay below: never to a program, which has no access to either."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_ho_data as D  # noqa: E402
import m10_ho_fidelity as F  # noqa: E402

DOCS = ROOT / "docs/scale001/m10/handover"
SRC = ROOT.parent / "external/scale001/out/m10ho/trusted/items.json"
DATA = ROOT.parent / "external/scale001/out/m10ho_r"
AUTH, LEDGER, WORK = DOCS / "m10ho_stage1r_authorization.json", DATA / "gpu_ledger_stage1r.jsonl", DATA / "stage1r"
LABEL = "ho_s1r_prefix"
CAPS = {"launches": 1, "gpu_h": 0.8, "api_usd": 0, "model_requests": 0, "training": False, "downloads": 0}
NEED, WORST_S = {"fallen": 6, "scenes": 3, "completed": 3, "mid_handover": 2}, 0.5 * 3600


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def items():
    return json.loads((DATA / "trusted/items.json").read_text())["items"]


def build(root):
    """CPU. The Stage 0 items, unchanged, with "prefix" (recorded actions of steps 1..T, as stored) and "expect" (the
    privileged record at T, as m10_ho_fidelity reads it) taken from the same recorded episode."""
    eps = {str(e["ep"]): e for e in D.episodes(root)}
    out = []
    for i in json.loads(SRC.read_text())["items"]:
        e, T = eps[i["archive"]["episode"]], int(i["trigger"]["trigger_step"])
        S = {r["step"]: r for r in e["steps"]}
        prefix = [S[k]["action"] for k in range(1, T + 1)]
        if prefix != i["trace"]["action"] or e["priv"][T]["objects"]["box"] != i["objects"]["box"]:
            raise SystemExit(f"{i['id']}: the recording does not match the Stage 0 item")
        out.append({**i, "prefix": prefix, "expect": F.expect(e["priv"][T], e["header"])})
    (DATA / "trusted").mkdir(parents=True, exist_ok=True)
    (DATA / "trusted/items.json").write_text(json.dumps({"source": str(SRC), "source_sha256": sha(SRC), "items": out}))
    return {"items": len(out), "mid_handover": sum(F.mid_handover(i["expect"]) for i in out if i["item_kind"] == "completed"), "sha256": sha(DATA / "trusted/items.json")}


def manifest():
    mods = ["m10_ho_stage1r.py", "m10_ho_fidelity.py", "m10_ho_data.py", "m10_ho_score.py", "m10_ho_scenes.py", "m10_e2e_stage1_launch.py", "scale001_m4r1_toolhost.py",
            "scale001_m4r1_scorer.py", "scale001_m4r1_scenes.py", "scale001_m4r1_driver.py", "scale001_m4_simguard.py", "scale001_m3_sidecar.py", "src/robot_agent/code_sandbox.py"]
    return {"stage": "ho_stage1r", "caps": CAPS, "label": LABEL, "need": NEED, "modules_sha256": {m: sha(ROOT / m) for m in mods}, "items_sha256": sha(DATA / "trusted/items.json"),
            "fidelity": {k: getattr(F, k) for k in ("BLOCK_M", "FINGER_M", "FOLLOW_M", "LYING_DEG", "MIN_FOLLOW", "HELD_Z_M")}}


def refusal():
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no Stage 1R authorization from the user"
    if a.get("manifest") != manifest():
        return "the authorization is for different files or limits"
    if WORK.exists():
        return f"{WORK} exists; Stage 1R runs once"
    return None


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
    log = {"end": "complete", "launches": []}
    try:
        why = SG.busy() or T._disk_refusal() or ("GPU limit" if DRV.gpu_used_s() + WORST_S > DRV.CAP_S else None)
        if why:
            log["end"] = f"stopped before {LABEL}: {why}"
            return log
        r = replay(T.Compact(HS.SCR.ScenePort(LABEL, "prefix")), items())
        log["launches"].append({"label": LABEL, "ok": r["error"] is None, "detail": r["error"]})
        if not SG.ensure_removed(f"scale001-m4r1-scn-{LABEL}"):
            log["end"] = "simulator could not be stopped"
    finally:
        (WORK / "run.json").write_text(json.dumps(log, indent=1) + "\n")
    return log


def replay(port, its):
    """The launch (trusted): per situation, the prefix rebuild, then the recorded actions after the trigger in chunks of 50,
    then the scorer's HOLD steps holding the last command. Every situation is replayed after its rebuild, valid or not, so a
    failed rebuild is described as well; validity is decided by finish()."""
    import m10_ho_score as HS
    rows, err = [], None
    try:
        for i in its:
            c = port(op="construct", item=HS.construct_item(i))
            L0 = port(op="labels")
            row = {"id": i["id"], "kind": i["kind"], "construct_valid": c["valid"], "fidelity": c.get("fidelity"), "prefix_steps": c.get("prefix_steps"), "pad_offset_m": c["pad_offset_m"],
                   "at_trigger": {k: L0[k] for k in ("objects", "check_success", "tilt_deg", "touching", "grippers_open", "fingers")}, "steps_used": 0}
            a, state = i["replay"]["actions"], c["state"]
            for k in range(0, len(a), 50):
                s = port(op="step", actions=a[k:k + 50])
                row["steps_used"], state = row["steps_used"] + len(a[k:k + 50]), s["state"]
            L = port(op="labels")
            port(op="step", actions=[list(state)] * HS.HOLD)
            L1 = port(op="labels")
            row.update(end="replayed", before_hold={"box": L["objects"]["box"], "touching": L["touching"]}, final={k: L1[k] for k in ("objects", "check_success", "tilt_deg", "touching", "grippers_open")})
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ("id", "construct_valid", "steps_used")}), flush=True)
    except RuntimeError as e:
        err = str(e)[:600]
    finally:
        wall = port.close()
    (port.dir / "score.json").write_text(json.dumps({"per_item": rows, "harness_error": err, "gpu_wall_s": wall}, indent=1, default=str))
    return {"error": err, "rows": len(rows)}


def judge(i, row):
    """The frozen rule for one situation; row: its record from the launch (None if the launch ended before it)."""
    if not row:
        return False, "not reached in the launch"
    if not row["construct_valid"]:
        return False, f"not valid at the trigger: {row['fidelity']}"
    n = row["steps_used"]
    return F.follows(row["before_hold"]["box"], i["replay"]["box_path"][n - 1] if n else None, n)


def finish(scorer=None):
    """The frozen rules applied to what the launch wrote. scorer: the scorer's output directory (the tests pass their own)."""
    import scale001_m4r1_driver as DRV
    scorer = Path(scorer or f"{DRV.OUT}/scorer")
    got = {r["id"]: r for r in json.loads((scorer / LABEL / "score.json").read_text())["per_item"]}
    stage1 = json.loads((ROOT.parent / "external/scale001/out/m10ho/stage1/result.json").read_text())["situations"] if (ROOT.parent / "external/scale001/out/m10ho/stage1/result.json").exists() else {}
    out, keep = {"situations": {}}, []
    for i in items():
        ok, why = judge(i, got.get(i["id"]))
        out["situations"][i["opaque"]] = {"kind": i["item_kind"], "scene": i["seed"], "mid_handover": F.mid_handover(i["expect"]), "faithful": ok, "why": why,
                                          "fidelity": (got.get(i["id"]) or {}).get("fidelity"), "stage1_kept": (stage1.get(i["opaque"]) or {}).get("kept")}
        if ok:
            keep.append(i)
    f = [i for i in keep if i["item_kind"] == "fallen"]
    c = [i for i in keep if i["item_kind"] == "completed"]
    out["kept"] = {"fallen": len(f), "fallen_scenes": len({i["seed"] for i in f}), "completed": len(c), "mid_handover": sum(F.mid_handover(i["expect"]) for i in c)}
    k = out["kept"]
    out["go_on"] = k["fallen"] >= NEED["fallen"] and k["fallen_scenes"] >= NEED["scenes"] and k["completed"] >= NEED["completed"] and k["mid_handover"] >= NEED["mid_handover"]
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "items_faithful.json").write_text(json.dumps({"source_tag": "ho_r", "items": keep}))
    (WORK / "result.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    f = {"build": lambda: build(sys.argv[2]), "manifest": manifest, "run": run, "finish": finish}.get(cmd)
    print(json.dumps(f(), indent=1) if f else __doc__, file=sys.stderr if cmd == "run" else sys.stdout)
