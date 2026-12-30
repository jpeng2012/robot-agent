#!/usr/bin/env python3
"""SCALE001-M10 block handover, Stage 0: recorded pi0.5 episodes -> situations an agent may read, and the trusted items the
handover scorer rebuilds them from. CPU only; TRUSTED SIDE (it reads simulator truth to select, rebuild and check).

  policy-venv/bin/python -B m10_ho_data.py build <dir with m1b2/ and m1b2b/ restored> <out dir>
  policy-venv/bin/python -B m10_ho_data.py check <out dir>                 leak and partition checks

Source: the closed M1-B2 / M1-B2b handover evaluations (pi0.5 alone, 18 episodes with the simulator's own record), restored
from the lossless archives. The 10 earlier M1-B1 episodes have no simulator record and are not used.
Reused: m10_e2e_data (frames, file hashes), m10_experience.leak_refusals, m7 library access and record fields.

THE SELECTION (frozen before any rebuild). Triggers are those of the handover calling rule (m10_ho_calling): 50 steps after
each gripper opening by pi0.5, unless another gripper event comes first. A situation is one trigger:
  - "fallen": in an episode the policy did not complete, the first trigger at which the block lies on the table (tilt > 60
    degrees, centre below 0.80 m; simulator record) with at least 300 steps left;
  - "completed": in an episode the policy completed, its first trigger (the moment a call would interrupt a success).
Every such situation is used; all go to the agent. The independent test is Stage 3 on new scenes (13000-13039), which no
recording, item or agent file touches."""
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

import m10_e2e_data as D
import m10_experience as X
import m10_ho_calling as CR
import m10_library as ML
import m7_capability_record as CRD
import m7_library_access as ACC

PROGRAM = "cap_90284a70d9c9"
SETTLE, LEFT_MIN, REPLAY_MAX = 50, 300, 100
TEST_SCENES = list(range(13000, 13040))
FORBIDDEN = ("fallen", "lying", "tipped", "upright", "oracle", "privileged", "on_target", "heldout", "held_out", "disrupted", "intact", "simulator record", "tilt")
LIB_FIELDS = ("identifier", "version", "provenance", "lifecycle_status", "promotion_status", "functional_interface", "backend_compatibility", "dependencies", "known_limitations",
              "required_observations", "supported_actions", "termination_conditions", "implementation_sha256")
NOTE = ("Recorded simulation episodes of the policy alone, without any program. `robot` files hold what the robot itself measured or received; `records` are kept by "
        "the people who ran the episodes and were not visible to the robot. Nobody has judged or sorted the situations for you.")


def h(text, n=16):
    return hashlib.sha256(f"m10ho|{text}".encode()).hexdigest()[:n]


def tilt(q):
    w, x, y, z = q
    return math.degrees(math.acos(max(-1.0, min(1.0, abs(1 - 2 * (x * x + y * y))))))


# ------------------------------------------------------------------ the archive (trusted)
def triggers(steps):
    """[(release_step, release_index, trigger_step)] under the handover rule; pi0.5 alone, so every opening is the policy's."""
    out, pend, prev, n = [], None, None, 0
    for r in steps:
        g = (r["state"][6] >= 0.5, r["state"][13] >= 0.5)
        if prev is not None:
            for a, b in zip(prev, g):
                if a != b:
                    pend = None
                    if b:
                        n += 1
                        pend = (r["step"], n, r["step"] + SETTLE) if n >= CR.RELEASE_INDEX_N else None
        prev = g
        if pend and pend[2] == r["step"]:
            out.append(pend)
            pend = None
    return out


def episodes(root):
    out = []
    for ep in sorted(p for p in Path(root).glob("*/*handover_block*/record/ep*_seed*") if p.is_dir()):
        s = json.loads((ep / "summary.json").read_text())
        pf = sorted(ep.parents[1].glob(f"privileged/priv_handover_block_seed{s['seed']}_{ep.name.split('_')[0]}.jsonl")) or sorted(ep.parents[1].glob(f"privileged/priv_handover_block_seed{s['seed']}.jsonl"))
        if not pf:
            continue
        L = [json.loads(x) for x in open(pf[0])]
        out.append({"ep": ep, "summary": s, "steps": [json.loads(x) for x in open(ep / "steps.jsonl")], "header": L[0], "priv": {r["step"]: r for r in L[1:] if "step" in r}})
    return out


def lying(e, t):
    b = e["priv"][t]["objects"]["box"]
    return tilt(b[3:7]) > 60 and b[2] < 0.80


def select(eps):
    out = []
    for e in eps:
        tr = triggers(e["steps"])
        done, n = bool(e["summary"]["success_signal_seen"]), e["summary"]["steps"]
        pick = tr[:1] if done else [t for t in tr if t[2] in e["priv"] and lying(e, t[2]) and n - t[2] >= LEFT_MIN][:1]
        out += [(e, t, "completed" if done else "fallen") for t in pick]
    return out


def held(e, t):
    fl = e["header"]["finger_links"]
    return [side for side in ("left", "right") if any("box" in c[:2] and set(c[:2]) & set(fl[side]) for c in e["priv"][t]["contacts"])]


def item(e, t, kind, name):
    """The trusted item the handover scorer rebuilds the scene from, and the recorded continuation it is compared with."""
    rel, n, T = t
    S = {r["step"]: r for r in e["steps"]}
    o, s = e["priv"][T]["objects"], e["summary"]
    R = min(REPLAY_MAX, s["steps"] - T)
    return {"id": f"ho/{s['seed']}/{h(str(e['ep']), 6)}/{kind}", "opaque": name, "kind": "disrupted" if kind == "fallen" else "intact", "item_kind": kind, "seed": int(s["seed"]),
            "instruction": s["instruction"], "joint_cmd": S[T]["state"], "objects": {k: o[k] for k in ("box", "target_box")},
            "trace": {"step": [r["step"] for r in e["steps"] if 1 <= r["step"] <= T], "action": [r["action"] for r in e["steps"] if 1 <= r["step"] <= T],
                      "joint_cmd": [r["state"] for r in e["steps"] if 1 <= r["step"] <= T]},
            "events": [g for g in s["grip_events"] if g["step"] <= T], "trigger": {"release_step": rel, "trigger_step": T, "release_index": n},
            "replay": {"actions": [S[k]["action"] for k in range(T + 1, T + R + 1)], "box_path": [e["priv"][k]["objects"]["box"] if k in e["priv"] else None for k in range(T + 1, T + R + 1)]},
            "archive": {"scene": int(s["seed"]), "policy_seed": s.get("plan", {}).get("policy_seed"), "episode": str(e["ep"]), "completed": bool(s["success_signal_seen"]), "steps": s["steps"],
                        "held_at_trigger": held(e, T), "tilt_at_trigger": round(tilt(o["box"][3:7]), 1), "left": s["steps"] - T}}


def readable(e, it, d):
    """One situation, as files an agent may read: robot-side data and the operators' own record, no simulator truth. history.npz
    and trigger_obs.npz are added by Stage 1 from the rebuilt scene (the exact inputs of reset() and the first step())."""
    d.mkdir(parents=True)
    ep, s, T = e["ep"], e["summary"], it["trigger"]["trigger_step"]
    after = [r for r in e["steps"] if r["step"] > T]
    np.savez_compressed(d / "after.npz", step=np.array([r["step"] for r in after]), action=np.array([r["action"] for r in after]), joint_cmd=np.array([r["state"] for r in after]))
    head, frames, last = D._frames(ep, "head_camera"), {}, s["steps"]
    for tag, want in (("start", 0), ("trigger", T), ("plus_100", T + 100), ("plus_250", T + 250), ("last", last)):
        if want <= last:
            k = D._nearest(head, want)
            name = f"head_{k:04d}.jpg"
            if not (d / name).exists():
                shutil.copyfile(head[k], d / name)
            frames[tag] = {"file": name, "step": k}
    for cam in ("left_camera", "right_camera"):
        g = D._frames(ep, cam)
        k = D._nearest(g, T)
        shutil.copyfile(g[k], d / f"{cam.split('_')[0]}_{k:04d}.jpg")
        frames[f"trigger_{cam}"] = {"file": f"{cam.split('_')[0]}_{k:04d}.jpg", "step": k}
    rec = {"case": it["opaque"], "episode": "ep_" + h(str(ep), 8), "instruction": it["instruction"],
           "robot": {"trigger": it["trigger"], "frames": frames, "gripper_events_after": [g for g in s["grip_events"] if g["step"] > T]},
           "records": {"whole_task_completed": bool(s["success_signal_seen"]), "episode_steps": s["steps"]},
           "provenance": "simulated episode of the policy alone, recorded 2026-11; no program was called in it. The trigger is where a program would have been called."}
    (d / "record.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def library_entry(d):
    """The stored program as the library holds it: source and record, without its validation and safety evidence (they name
    scenes and evaluation partitions of the stacking task)."""
    lib = ACC.Library(ML.load())
    r = lib.records[PROGRAM]
    d.mkdir(parents=True)
    (d / "source.py").write_text(lib.read_source(PROGRAM, "acquisition_reference"))
    (d / "record.json").write_text(json.dumps({"id": PROGRAM, "family": r["family"], "acquired_for": "stack_blocks_three (another task)", **{k: CRD.value(r, k) for k in LIB_FIELDS}}, indent=1, default=str) + "\n")


def build(root, out):
    root, out = Path(root).resolve(), Path(out)
    sel = select(episodes(root))
    lot = sorted(sel, key=lambda x: h(f"{x[0]['ep'].relative_to(root)}|{x[1][2]}"))
    its = [item(e, t, k, f"case_{i:02d}") for i, (e, t, k) in enumerate(lot, 1)]
    recs = [readable(e, it, out / "agent" / it["opaque"]) for (e, _, _), it in zip(lot, its)]
    library_entry(out / "agent" / "library" / PROGRAM)
    (out / "agent" / "index.json").write_text(json.dumps({"note": NOTE, "cases": [{"case": r["case"], "episode": r["episode"], "trigger_step": r["robot"]["trigger"]["trigger_step"],
                                                                                     "release_index": r["robot"]["trigger"]["release_index"], "whole_task_completed": r["records"]["whole_task_completed"]} for r in recs]}, indent=1) + "\n")
    t = out / "trusted"
    t.mkdir(parents=True)
    f = t / "items.json"
    f.write_text(json.dumps({"source_tag": "ho", "items": its}))
    part = {"schema": "m10-ho-partition/1", "rule": __doc__.split("THE SELECTION")[1].strip(), "source_episodes": len({str(e["ep"]) for e, _, _ in sel}),
            "agent": {"items": len(its), "fallen": sum(i["item_kind"] == "fallen" for i in its), "completed": sum(i["item_kind"] == "completed" for i in its),
                      "scenes": sorted({i["seed"] for i in its}), "items_sha256": hashlib.sha256(f.read_bytes()).hexdigest()},
            "not_used": "episodes without a trigger that meets the rule; the 10 M1-B1 episodes (no simulator record)", "test_scenes": [TEST_SCENES[0], TEST_SCENES[-1]],
            "agent_files": D.file_hashes(out / "agent")}
    (t / "partition.json").write_text(json.dumps(part, indent=1) + "\n")
    return part


# ------------------------------------------------------------------ checks (fail closed)
def refusals(out):
    out, bad = Path(out), []
    part = json.loads((out / "trusted/partition.json").read_text())
    its = json.loads((out / "trusted/items.json").read_text())["items"]
    if (out / "stage1/agent_files.json").exists():                   # Stage 1 adds history.npz and trigger_obs.npz and drops what could not be rebuilt
        part["agent_files"] = json.loads((out / "stage1/agent_files.json").read_text())
        its = json.loads((out / "stage1/items_agent.json").read_text())["items"]
    names = {i["opaque"]: i for i in its}
    bad += ["two items share an id"] if len({i["id"] for i in its}) != len(its) else []
    bad += [f"test scene {i['seed']} in the items" for i in its if i["seed"] in TEST_SCENES]
    dirs = {p.name for p in (out / "agent").iterdir() if p.is_dir()} - {"library"}
    if dirs != set(names):
        bad.append(f"cases differ from the items: {sorted(dirs ^ set(names))}")
    hidden = sorted({v for i in its for v in (i["seed"], i["archive"]["policy_seed"]) if v is not None} | set(TEST_SCENES))
    for p in sorted((out / "agent").rglob("*")):
        if p.is_symlink():
            bad.append(f"{p.name}: link")
        if not p.is_file():
            continue
        rel = str(p.relative_to(out / "agent"))
        want = part["agent_files"].get(rel)
        if want is None:
            bad.append(f"{rel}: not in the partition")
        elif hashlib.sha256(p.read_bytes()).hexdigest() != want:
            bad.append(f"{rel}: changed")
        if p.parent.name == PROGRAM:                                      # the stored program and its record: hash only
            continue
        xy = [v[:2] for v in names[p.parent.name]["objects"].values()] if p.parent.name in names else [v[:2] for i in its for v in i["objects"].values()]
        if p.suffix == ".json":
            text, rec = p.read_text(), json.loads(p.read_text())
            bad += [f"{rel}: {x}" for x in X.leak_refusals(rec, [(float(s), "int") for s in hidden] + [(x, "m") for v in xy for x in v])]
            bad += [f"{rel}: word {w!r}" for w in FORBIDDEN if w in text.lower()]
        elif p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                for k in z.files:
                    a = np.atleast_2d(z[k])
                    if a.dtype.kind == "f" and any(np.any(np.any(np.abs(a - x) < 1e-6, axis=-1) & np.any(np.abs(a - y) < 1e-6, axis=-1)) for x, y in xy):
                        bad.append(f"{rel}: array {k} holds an object position")
                    if z[k].dtype.kind in "iu" and np.isin(z[k], hidden).any() and "image" not in k:
                        bad.append(f"{rel}: array {k} holds a scene number")
    missing = set(part["agent_files"]) - {str(p.relative_to(out / "agent")) for p in (out / "agent").rglob("*") if p.is_file()}
    return bad + [f"{m}: missing" for m in sorted(missing)]


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"] and len(sys.argv) == 4:
        r = build(sys.argv[2], sys.argv[3])
        print(json.dumps({k: v for k, v in r.items() if k not in ("agent_files", "rule")}, indent=1))
    elif sys.argv[1:2] == ["check"] and len(sys.argv) == 3:
        r = refusals(sys.argv[2])
        print(json.dumps({"ok": not r, "refusals": r[:20]}, indent=1))
        sys.exit(1 if r else 0)
    else:
        sys.exit(__doc__)
