#!/usr/bin/env python3
"""SCALE001-M10 block handover, Stage 2 preparation (CPU, TRUSTED SIDE; policy-venv). PREPARED 2026-12-11 (turn 64).
Builds the frozen evaluation sets and the agent's evidence folder for the acquisition session (m10_ho.py). Runs nothing in a
simulator.

  policy-venv/bin/python -B m10_ho_stage2.py prepare <dir with m1b2/ and m1b2b/ restored>
  policy-venv/bin/python -B m10_ho_stage2.py check                      leak and partition checks (m10_ho_data.refusals)

THE SETS (frozen from recorded results; no reconstruction is selected or repeated here):
  local         the 15 situations at least one rebuild reproduced faithfully. A situation Stage 1R rebuilt faithfully by
                recorded-prefix replay uses that item (prefix mode); otherwise the pose item Stage 1 kept (pose mode). The
                scorer already rebuilds each item by its own mode (an item with "prefix" is replayed). Each item carries
                "rebuild" and "provenance" (stage, record file and the fidelity evidence that admitted it).
  continuation  the 10 prefix-faithful situations (Stage 1R items_faithful.json, unchanged), the recorded prefixes Stage 1C used
                (stage1c_prep/prefix, unchanged), and the frozen baseline: Stage 1C arm A records (pi0.5 alone; never rerun).

THE EVIDENCE FOLDER. Stage 0's builder (m10_ho_data.build) is rerun on the recordings into a scratch folder; its files must be
byte-identical to Stage 0's partition, which shows they are Stage 0's evidence (the episode labels hash the recordings'
path, so the recordings must be restored where Stage 0 read them; built 2026-12-11 from the scratchpad copy). The 15 situations' folders are taken from it.
history.npz and trigger_obs.npz (the exact inputs of reset() and of the first step() in a rebuilt scene) exist only where
Stage 1 wrote them: the 9 pose-kept situations. Stage 1R kept camera images only, so the 6 situations only prefix replay
rebuilds get no such inputs (rebuilding them needs a simulator); check_program is offered on the 9, scoring covers all 15.
For 4 situations (both rebuilds faithful) the inputs come from the pose rebuild while scoring replays the prefix; both
were within the frozen 1 cm block tolerance at the trigger.
Layout: the one m10_ho_data.refusals reads, unchanged (trusted/partition.json, trusted/items.json, stage1/items_agent.json,
stage1/agent_files.json, agent/)."""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_ho_data as D  # noqa: E402

DOCS = ROOT / "docs/scale001/m10/handover"
OUT = ROOT.parent / "external/scale001/out"
DATA, S2 = OUT / "m10ho", OUT / "m10ho/stage2"
POSE_ITEMS, POSE_RESULT = DATA / "stage1/items_agent.json", DATA / "stage1/result.json"
PREFIX_ITEMS, PREFIX_RESULT = OUT / "m10ho_r/stage1r/items_faithful.json", DOCS / "stage1r/result.json"
CONT_PREFIX, CONT_BASELINE = OUT / "m10ho_r/stage1c_prep/prefix", DOCS / "stage1c/records_A.json"
LOCAL, CONT = S2 / "stage1/items_agent.json", S2 / "trusted/items_cont.json"
CHECK_FILES = ("history.npz", "trigger_obs.npz")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def local_items():
    """The frozen 15-situation local set: prefix item if Stage 1R kept it, else the pose item Stage 1 kept."""
    pre = {i["opaque"]: i for i in json.loads(PREFIX_ITEMS.read_text())["items"]}
    pose = {i["opaque"]: i for i in json.loads(POSE_ITEMS.read_text())["items"]}
    r1r, r1 = json.loads(PREFIX_RESULT.read_text())["situations"], json.loads(POSE_RESULT.read_text())["situations"]
    out = []
    for k in sorted(set(pre) | set(pose)):
        if k in pre:
            i = {**pre[k], "rebuild": "prefix", "provenance": {"stage": "1R", "record": "docs/scale001/m10/handover/stage1r/result.json", "why": r1r[k]["why"], "fidelity": r1r[k]["fidelity"],
                                                             "also_pose_faithful": k in pose}}
        else:
            i = {**pose[k], "rebuild": "pose", "provenance": {"stage": "1", "record": "external/scale001/out/m10ho/stage1/result.json", "why": r1[k]["why"]}}
        assert ("prefix" in i) == (i["rebuild"] == "prefix")
        out.append(i)
    return out


def prepare(recordings, s2=S2):
    s2 = Path(s2)
    if s2.exists():
        sys.exit(f"{s2} exists; Stage 2 data are built once")
    its = local_items()
    part0 = json.loads((DATA / "trusted/partition.json").read_text())
    stage1_files = json.loads((DATA / "stage1/agent_files.json").read_text())
    with tempfile.TemporaryDirectory() as t:
        D.build(recordings, Path(t) / "s0")
        a0 = Path(t) / "s0/agent"
        if D.D.file_hashes(a0) != part0["agent_files"]:
            sys.exit("the rebuilt Stage 0 evidence differs from Stage 0's partition; nothing was written")
        (s2 / "agent").mkdir(parents=True)
        shutil.copytree(a0 / "library", s2 / "agent/library")
        check = []
        for i in its:
            k = i["opaque"]
            shutil.copytree(a0 / k, s2 / "agent" / k)
            if all((DATA / "agent" / k / f).exists() for f in CHECK_FILES):
                for f in CHECK_FILES:
                    assert sha(DATA / "agent" / k / f) == stage1_files[f"{k}/{f}"]
                    shutil.copyfile(DATA / "agent" / k / f, s2 / "agent" / k / f)
                check.append(k)
        idx = json.loads((a0 / "index.json").read_text())
    keep = {i["opaque"] for i in its}
    idx["cases"] = [{**c, "offline_check_inputs": c["case"] in check} for c in idx["cases"] if c["case"] in keep]
    (s2 / "agent/index.json").write_text(json.dumps(idx, indent=1) + "\n")
    cont = sorted(i["opaque"] for i in json.loads(PREFIX_ITEMS.read_text())["items"])
    (s2 / "agent/continuation.json").write_text(json.dumps({"note": "the situations continuation_score runs: each episode is replayed to its trigger, then your program and the policy "
                                                                    "continue for steps_after_trigger steps in all", "cases": cont, "steps_after_trigger": 600}, indent=1) + "\n")
    (s2 / "trusted").mkdir()
    shutil.copyfile(DATA / "trusted/partition.json", s2 / "trusted/partition.json")
    shutil.copyfile(DATA / "trusted/items.json", s2 / "trusted/items.json")
    (s2 / "stage1").mkdir()
    (s2 / "stage1/items_agent.json").write_text(json.dumps({"source_tag": "ho", "items": its}))
    (s2 / "stage1/agent_files.json").write_text(json.dumps(D.D.file_hashes(s2 / "agent"), indent=1) + "\n")
    shutil.copyfile(PREFIX_ITEMS, s2 / "trusted/items_cont.json")
    return summary(s2)


def summary(s2=S2):
    s2 = Path(s2)
    its = json.loads((s2 / "stage1/items_agent.json").read_text())["items"]
    cont = json.loads((s2 / "trusted/items_cont.json").read_text())["items"]
    idx = json.loads((s2 / "agent/index.json").read_text())
    base = json.loads(CONT_BASELINE.read_text())
    return {"local": {"situations": len(its), "prefix": sorted(i["opaque"] for i in its if i["rebuild"] == "prefix"), "pose": sorted(i["opaque"] for i in its if i["rebuild"] == "pose"),
                      "from_failed_episodes": sum(i["kind"] == "disrupted" for i in its), "from_completed_episodes": sum(i["kind"] == "intact" for i in its), "sha256": sha(s2 / "stage1/items_agent.json")},
            "continuation": {"situations": sorted(i["opaque"] for i in cont), "sha256": sha(s2 / "trusted/items_cont.json"), "items_equal_stage1r": sha(s2 / "trusted/items_cont.json") == sha(PREFIX_ITEMS),
                             "baseline": {"file": str(CONT_BASELINE.relative_to(ROOT)), "sha256": sha(CONT_BASELINE), "completed": sorted(k for k, v in base.items() if v["success"]),
                                          "covers_all": sorted(base) == sorted(i["opaque"] for i in cont)},
                             "prefix_files": {p.name: sha(p) for p in sorted(CONT_PREFIX.glob("*.jsonl"))}},
            "offline_check_cases": sorted(c["case"] for c in idx["cases"] if c["offline_check_inputs"]), "agent_files_sha256": sha(s2 / "stage1/agent_files.json"),
            "leaks": D.refusals(s2)}


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["prepare"] and len(sys.argv) == 3:
        print(json.dumps(prepare(sys.argv[2]), indent=1))
    elif cmd == ["check"]:
        r = summary()
        print(json.dumps(r, indent=1))
        sys.exit(1 if r["leaks"] else 0)
    else:
        sys.exit(__doc__)
