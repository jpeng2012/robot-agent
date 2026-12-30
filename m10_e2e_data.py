#!/usr/bin/env python3
"""SCALE001-M10 end-to-end stacking experiment: archived episodes -> situations an agent may read, and the trusted items
the M4 scorer rebuilds them from. CPU only; TRUSTED SIDE (it reads simulator truth to rebuild scenes and to split).

  policy-venv/bin/python -B m10_e2e_data.py build <restored m4r1 dir> <out dir>    out/agent (readable), out/trusted (never)
  policy-venv/bin/python -B m10_e2e_data.py check <out dir>                        leak and partition checks

A situation is one call of the stored program by the runtime trigger, in the two closed evaluations of 2026-12-04/05.
Reused: the item builder (scale001_m4r1_items._base), the archive's stack labels (scale001_m4v1_analyze), the runtime's
history and observation records (scale001_m3_runtime), the leak check (m10_experience.leak_refusals).

THE SPLIT (by scene, frozen): scenes fall into three groups by what the stored program did there (left a broken stack
broken; restored every one; was only ever called with the stack standing). Within a group, scenes are ordered by the hash of
their number and dealt alternately: agent, held out. All broken-stack calls of group 1 are used; one per scene of group 2
(at most 6 a side) and group 3 (at most 4 a side)."""
import collections
import glob
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

import m10_experience as X
import m7_capability_record as CR
import m7_library_access as ACC
import scale001_m3_runtime as RT
import scale001_m4r1_items as ITEMS
import scale001_m4v1_analyze as V1

PROGRAM = "cap_1efe54cf8c5d"
PER_SIDE = {"restored": 6, "standing": 4}
SIDES = ("agent", "held_out")
FORBIDDEN = ("b2_on_b1", "stacked", "disrupted", "natural", "oracle", "privileged", "not_restored", "heldout", "held_out")
NOTE = ("Recorded simulation episodes. `robot` files hold what the robot itself measured or received; `records` are kept by the people who ran the episodes "
        "and were not visible to the robot. Nobody has judged or sorted the situations for you.")


def h(text, n=16):
    return hashlib.sha256(f"m10e2e|{text}".encode()).hexdigest()[:n]


# ------------------------------------------------------------------ what is in the archive (trusted)
def calls(root):
    """Every call by the runtime trigger, with whether the stack stood before and after (simulator truth)."""
    out = []
    for f in sorted(glob.glob(f"{root}/v1_b*/record/ep*/summary.json") + glob.glob(f"{root}/rcv1_p*/record/ep*/summary.json")):
        ep, s = Path(f).parent, json.loads(Path(f).read_text())
        p = s["plan"]
        if p["arm"] != "F" or (f.find("/rcv1_") >= 0 and (p.get("ownership") != "continuation" or "1efe54cf8c5d" not in p.get("capability", ""))):
            continue
        if not s["capability"]["invocations"]:
            continue
        hdr, recs = V1._priv_rows(str(ep))
        for inv in s["capability"]["invocations"]:
            if inv["release_index"] < 0:                               # the program called itself again; not a trigger
                continue
            t = V1.invocation_facts(str(ep), inv, recs, hdr)
            out.append({"ep": ep, "summary": s, "scene": s["seed"], "policy_seed": p["policy_seed"], "inv": inv, "before": t["stacked_at_start"], "after": t["stacked_at_end"]})
    return out


def split(cs):
    """{side: [call]} by the frozen rule. Calls whose state before is unclear are not used."""
    by = collections.defaultdict(list)
    for c in cs:
        if c["before"] is not None:
            by[c["scene"]].append(c)
    group = {s: "unrestored" if any(c["before"] is False and not c["after"] for c in v) else "restored" if any(c["before"] is False for c in v) else "standing" for s, v in by.items()}
    out = {k: [] for k in SIDES}
    for g in ("unrestored", "restored", "standing"):
        for i, s in enumerate(sorted((s for s in group if group[s] == g), key=h)):
            side = SIDES[i % 2]
            if g != "unrestored" and i // 2 >= PER_SIDE[g]:
                continue
            use = [c for c in by[s] if c["before"] is (g == "standing")]
            out[side] += use if g == "unrestored" else use[:1]
    return out, group


# ------------------------------------------------------------------ building
def item(c, name):
    """The trusted item the M4 scorer rebuilds the scene from (its format, unchanged)."""
    t = {k: c["inv"][k] for k in ("release_step", "trigger_step", "release_index")}
    ITEMS.OUT = str(c["ep"].parents[3].parent)                        # <root>/..; episode paths are relative to it
    it = ITEMS._base(str(c["ep"].relative_to(ITEMS.OUT)), t, "intact" if c["before"] else "recorded_disrupted", "e2e")
    return {**it, "id": f"{it['id']}/call{c['inv']['invocation']}", "opaque": name, "archive": {"scene": c["scene"], "policy_seed": c["policy_seed"], "invocation": c["inv"]["invocation"], "end": c["inv"]["end"], "before": c["before"], "after": c["after"]}}


def _rt(ep, seed):
    f = glob.glob(f"{ep.parents[1]}/rt/rt_*seed{seed}_{ep.name.split('_')[0]}.jsonl")[0]
    rows = [json.loads(x) for x in open(f)]
    return rows[0], {r["step"]: r for r in rows[1:]}


def _frames(ep, cam):
    out = {int(p.name[1:5]): p for p in sorted((ep / "frames_native").glob(f"s*_{cam}.jpg"))}      # at one step all variants show the same scene
    return out


def _nearest(steps, want):
    return min(steps, key=lambda s: (abs(s - want), s))


def file_hashes(d):
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(d).rglob("*")) if p.is_file()}


def readable(c, it, d):
    """One situation, as files an agent may read. Only robot-side data and the operators' own record; no simulator truth."""
    d.mkdir(parents=True)
    ep, s, inv, T = c["ep"], c["summary"], c["inv"], it["trigger"]["trigger_step"]
    hdr, rt = _rt(ep, s["seed"])
    RT.write_npz(d / "history.npz", RT.history_record(hdr, it["trace"], [], it["events"], {**it["trigger"], "invocation": inv["invocation"]}, it["instruction"]))
    steps = [json.loads(x) for x in open(ep / "steps.jsonl")]
    after = [x for x in steps if x["step"] > T]
    r = [rt[x["step"]] for x in after if x["step"] in rt]
    np.savez_compressed(d / "after.npz", step=np.array([x["step"] for x in after]), action=np.array([x["action"] for x in after]), joint_cmd=np.array([x["state"] for x in after]),
                        by_program=np.array([x["source"] != "policy" for x in after]), measured_step=np.array([x["step"] for x in r]), gripper_measured=np.array([x["gripper_measured"] for x in r]),
                        tcp_left=np.array([x["tcp_pose"]["left"] for x in r]), tcp_right=np.array([x["tcp_pose"]["right"] for x in r]))
    head, frames, last = _frames(ep, "head_camera"), {}, s["steps"]
    for tag, want in (("start", 0), ("trigger", T), ("program_end", inv["end_step"]), ("plus_100", inv["end_step"] + 100), ("plus_250", inv["end_step"] + 250), ("last", last)):
        if want <= last:
            k = _nearest(head, want)
            name = f"head_{k:04d}.jpg"
            if name not in {x["file"] for x in frames.values()}:
                shutil.copyfile(head[k], d / name)
            frames[tag] = {"file": name, "step": k}
    for cam in ("left_camera", "right_camera"):
        g = _frames(ep, cam)
        k = _nearest(g, T)
        shutil.copyfile(g[k], d / f"{cam.split('_')[0]}_{k:04d}.jpg")
        frames[f"trigger_{cam}"] = {"file": f"{cam.split('_')[0]}_{k:04d}.jpg", "step": k}
    rec = {"case": it["opaque"], "episode": "ep_" + h(str(ep.relative_to(ITEMS.OUT)), 8), "instruction": it["instruction"],
           "robot": {"trigger": {**it["trigger"], "invocation": inv["invocation"]}, "frames": frames,
                     "gripper_events_after": [g for g in s["grip_events"] if g["step"] > T]},
           "stored_program": {"id": PROGRAM, "ended_as": inv["end"], "its_last_message": (inv.get("decisions") or [{}])[-1].get("evidence", ""), "started_step": inv["start_step"], "ended_step": inv["end_step"],
                              "steps_it_moved": inv["steps"], "calls": inv["calls"], "compute_s": inv["compute_s"]},
           "records": {"whole_task_completed": bool(s["success_signal_seen"]), "episode_steps": s["steps"]},
           "provenance": "simulated episode, recorded 2026-12; the policy was in control before the trigger and after the program ended"}
    (d / "record.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def library_entry(d):
    """What the agent may read about the stored program: its source and its record's interface, status and termination. Its
    recorded limitations are left out: they name scenes and contain people's analysis."""
    lib = ACC.Library()
    r = lib.records[PROGRAM]
    d.mkdir(parents=True)
    (d / "source.py").write_text(lib.read_source(PROGRAM, "acquisition_reference"))
    (d / "record.json").write_text(json.dumps({"id": PROGRAM, "status": "experimental: not validated, not qualified", **{k: CR.value(r, k) for k in ("functional_interface", "implementation_sha256", "termination_conditions")}}, indent=1) + "\n")


def build(root, out):
    root, out = Path(root).resolve(), Path(out)
    cs = calls(str(root))
    sides, group = split(cs)
    part = {"schema": "m10-e2e-partition/1", "rule": __doc__.split("THE SPLIT")[1].strip(), "archive_calls": len(cs),
            "stack_down_before": sum(c["before"] is False for c in cs), "of_those_restored": sum(c["before"] is False and bool(c["after"]) for c in cs), "sides": {}}
    for side in SIDES:
        lot = sorted(sides[side], key=lambda c: h(f"{c['ep'].relative_to(root)}|{c['inv']['invocation']}"))
        its = [item(c, f"{'case' if side == 'agent' else 'test'}_{i:02d}") for i, c in enumerate(lot, 1)]
        if side == "agent":
            recs = [readable(c, it, out / "agent" / it["opaque"]) for c, it in zip(lot, its)]
            library_entry(out / "agent" / "library" / PROGRAM)
            (out / "agent" / "index.json").write_text(json.dumps({"note": NOTE, "cases": [
                {k: v for k, v in {"case": r["case"], "episode": r["episode"], "trigger_step": r["robot"]["trigger"]["trigger_step"], "invocation": r["robot"]["trigger"]["invocation"], "program_ended_as": r["stored_program"]["ended_as"],
                                   "program_message": r["stored_program"]["its_last_message"], "program_steps": r["stored_program"]["steps_it_moved"], "whole_task_completed": r["records"]["whole_task_completed"]}.items()} for r in recs]}, indent=1) + "\n")
        t = out / "trusted"
        t.mkdir(parents=True, exist_ok=True)
        f = t / f"items_{side}.json"
        f.write_text(json.dumps({"source_tag": "e2e", "items": its}))
        scenes = sorted({c["scene"] for c in lot})
        part["sides"][side] = {"items": len(its), "scenes": scenes, "items_sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                               "unrestored": sum(c["before"] is False and not c["after"] for c in lot), "unrestored_scenes": len({c["scene"] for c in lot if c["before"] is False and not c["after"]}),
                               "restored": sum(c["before"] is False and bool(c["after"]) for c in lot), "standing": sum(bool(c["before"]) for c in lot)}
    part["agent_files"] = file_hashes(out / "agent")
    part["scene_groups"] = {g: sorted(s for s in group if group[s] == g) for g in sorted(set(group.values()))}
    (out / "trusted" / "partition.json").write_text(json.dumps(part, indent=1) + "\n")
    return part


# ------------------------------------------------------------------ checks (fail closed)
def refusals(out):
    out, bad = Path(out), []
    part = json.loads((out / "trusted/partition.json").read_text())
    its = {s: json.loads((out / f"trusted/items_{s}.json").read_text())["items"] for s in SIDES}
    if (out / "stage1/agent_files.json").exists():                   # Stage 1 adds trigger_obs.npz and drops what could not be rebuilt
        part["agent_files"] = json.loads((out / "stage1/agent_files.json").read_text())
        its["agent"] = json.loads((out / "stage1/items_agent.json").read_text())["items"]
    a, b = ({i["archive"]["scene"] for i in its[s]} for s in SIDES)
    ids = [i["id"] for s in SIDES for i in its[s]]
    bad += ["two items share an id"] if len(ids) != len(set(ids)) else []
    bad += [f"scene {s} is on both sides" for s in sorted(a & b)]
    names = {i["opaque"]: i for i in its["agent"]}
    dirs = {p.name for p in (out / "agent").iterdir() if p.is_dir()} - {"library"}
    if dirs != set(names):
        bad.append(f"cases differ from the agent's items: {sorted(dirs ^ set(names))}")
    hidden = [i["seed"] for s in SIDES for i in its[s]]
    for p in sorted((out / "agent").rglob("*")):
        if p.is_symlink():
            bad.append(f"{p.name}: link")
        if not p.is_file():
            continue
        rel = str(p.relative_to(out / "agent"))
        want = part["agent_files"].get(rel)
        if want is None:
            bad.append(f"{rel}: not in the partition")
        elif want and hashlib.sha256(p.read_bytes()).hexdigest() != want:
            bad.append(f"{rel}: changed")
        if p.parent.name == PROGRAM:                                      # the stored program and its record: hash only
            if hashlib.sha256(p.read_bytes()).hexdigest() != want:
                bad.append(f"{rel}: changed")
            continue
        xy = [v[:2] for v in names[p.parent.name]["blocks"].values()] if p.parent.name in names else []
        if p.suffix == ".json":
            text, rec = p.read_text(), json.loads(p.read_text())
            values = [(float(s), "int") for s in hidden] + [(x, "m") for v in xy for x in v]
            bad += [f"{rel}: {x}" for x in X.leak_refusals(rec, values)]
            bad += [f"{rel}: word {w!r}" for w in FORBIDDEN if w in text.lower()]
        elif p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                for k in z.files:
                    a = np.atleast_2d(z[k])                           # one equal number is a coincidence of rounding; a block's x and y in one row is not
                    if a.dtype.kind == "f" and any(np.any(np.any(np.abs(a - x) < 1e-6, axis=-1) & np.any(np.abs(a - y) < 1e-6, axis=-1)) for x, y in xy):
                        bad.append(f"{rel}: array {k} holds a block position")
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
