#!/usr/bin/env python3
"""SCALE001-M1-C query set and ground truth (OFFLINE; protocol docs/scale001/m1c/protocol.json).

Builds every verification query from RUNTIME-ACCESSIBLE signals only (commanded gripper transitions in the 14-D runtime
state, prediction-boundary times, the instruction), then attaches retrospective, EVALUATION-ONLY ground truth from the
privileged records. The two parts are written to separate fields: 'query' (what a deployable verifier may see) and 'gt'
(never passed to a runtime method).

  python scale001_m1c_data.py build <out.json>

Episodes: M1-B2a (60, rollout 1) and M1-B2b (48, rollouts 2-3). M1-B1 is excluded (no privileged record, 120x160
frames every 10 steps, no gripper-window frames)."""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_m1b2_labels as LB  # noqa: E402  (frozen layer-1 labeller: relations() and held runs)

S = "/home/user/workspace/robot_policy/external/scale001/out"
TASKS = ("hanging_mug", "handover_block", "turn_switch", "place_empty_cup", "stack_blocks_three", "stamp_seal")
FIT_SEEDS = (3110, 3111, 3112, 3113)               # declared partition: first four development seeds fit/calibration
EVAL_SEEDS = (3114, 3115, 3116, 3117, 3118, 3119)  # last six internal evaluation
MIN_LAG, BOUNDARY = 10, 50
# runtime plan (declared from the instruction semantics of each task; release index k counts commanded-gripper opens, any arm)
RELATIONS = {"hanging_mug": [("engaged", 2)], "handover_block": [("on_target", 2)], "place_empty_cup": [("on_coaster", 1)],
             "stamp_seal": [("aligned", 1)], "stack_blocks_three": [("b2_on_b1", 2), ("b3_on_b2", 3)], "turn_switch": []}
PLACE_RADIUS = 0.05                                 # oracle-event rule: mover within 5 cm (xy) of its target at the query


def episodes():
    out = []
    for f in sorted(glob.glob(f"{S}/m1b2/b2_*/record/episodes.jsonl")):
        b = f.split("/")[-3]
        for e in map(json.loads, open(f)):
            task = b[3:-5]
            out.append({"source": "B2a", "task": task, "seed": e["seed"], "rollout": 1, "rec": f"{os.path.dirname(f)}/ep{e['episode']:02d}_seed{e['seed']}",
                        "priv": f"{S}/m1b2/{b}/privileged/priv_{task}_seed{e['seed']}.jsonl", "success": e["success_signal_seen"], "steps": e["steps"],
                        "instruction": e["instruction"], "closed_by": e["closed_by"]})
    for f in sorted(glob.glob(f"{S}/m1b2b/b2b_*/record/episodes.jsonl")):
        b = f.split("/")[-3]
        task = b[4:].replace("_rerun", "")
        for e in map(json.loads, open(f)):
            if e["closed_by"] not in ("terminated", "truncated"):
                continue
            out.append({"source": "B2b", "task": task, "seed": e["seed"], "rollout": e["plan"]["rollout"], "rec": f"{os.path.dirname(f)}/ep{e['episode']:02d}_seed{e['seed']}",
                        "priv": f"{S}/m1b2b/{b}/privileged/priv_{task}_seed{e['seed']}_ep{e['episode']:02d}.jsonl", "success": e["success_signal_seen"], "steps": e["steps"],
                        "instruction": e["instruction"], "closed_by": e["closed_by"], "policy_seed": e["plan"]["policy_seed"]})
    return out


def grip_events(steps):
    ev, prev = [], None
    for s in steps:
        g = (s["state"][6], s["state"][13]) if s.get("state") else None
        if g and prev:
            for arm, a0, a1 in (("left", prev[0], g[0]), ("right", prev[1], g[1])):
                if (a0 >= 0.5) != (a1 >= 0.5):
                    ev.append({"step": s["step"], "arm": arm, "kind": "close" if a1 < 0.5 else "open"})
        prev = g
    return ev


def frames(rec):
    fs = glob.glob(f"{rec}/frames_native/s*_head_camera.jpg")
    out = {}
    for f in fs:
        st, kind = int(os.path.basename(f)[1:5]), os.path.basename(f).split("_")[1]
        out.setdefault(st, set()).add(kind)
    return out


def held_intervals(lab):
    """arm -> list of (start, end_exclusive) held runs from the frozen labeller's events."""
    iv = {"left": [], "right": []}
    open_ = {}
    for e in lab["events"]:
        if e["predicate"] == "object_acquired":
            open_[(e["object"], e["arm"])] = e["step"]
        elif e["predicate"] in ("object_released", "object_lost") and (e["object"], e["arm"]) in open_:
            iv[e["arm"]].append((open_.pop((e["object"], e["arm"])), e["step"]))
    for (o, arm), a in open_.items():
        iv[arm].append((a, 10 ** 6))
    return iv


def mover_target(task, R, r, H):
    fp, ob, at = r["functional_points"], r["objects"], H["task_attribute_entities"]
    p = lambda a: np.asarray(ob[at[a]][:3])  # noqa: E731
    if R == "engaged":
        return np.asarray(fp["mug"][0]), (p("rack") + np.asarray(fp["rack"][0])) / 2
    if R == "on_target":
        return np.asarray(fp["box"][0]), np.asarray(fp["target_box"][1])
    if R == "on_coaster":
        return np.asarray(fp["cup"][0]), np.asarray(fp["coaster"][0])
    if R == "aligned":
        return p("seal"), np.asarray(H["static_task_attributes"]["target_pose"][:3])
    if R == "b2_on_b1":
        return p("block2"), p("block1")
    if R == "b3_on_b2":
        return p("block3"), p("block2")


def stamp_color(instr):
    m = re.search(r"\b(Purple|Beige|Yellow|Indigo|Turquoise|Gray|Lime|Navy|Red|Green|Blue|Pink|Orange|Brown|White|Black|Cyan|Magenta|Teal|Olive|Maroon|Gold|Silver|Violet)\b", instr)
    return m.group(1).lower() if m else None


def build(out_path):
    Q, eps_out = [], []
    for ep in episodes():
        steps = [json.loads(l) for l in open(f"{ep['rec']}/steps.jsonl")]
        P = [json.loads(l) for l in open(ep["priv"])]
        H, recs = P[0], {x["step"]: x for x in P[1:] if "step" in x}
        lab = LB.label(ep["priv"], f"{ep['rec']}/steps.jsonl")
        contacts_ok = ep["task"] != "stack_blocks_three" or any(c[0].startswith("box#") or c[1].startswith("box#") for r in recs.values() for c in r["contacts"])
        held = held_intervals(lab)
        fr = frames(ep["rec"])
        preds = sorted(s for s, k in fr.items() if "pred" in k)
        last = max((s for s, k in fr.items() if "last" in k), default=None)
        ev = grip_events(steps)
        pid = f"{ep['task']}|{ep['seed']}"
        part = "fit" if ep["seed"] in FIT_SEEDS else "eval"
        eid = f"{pid}|r{ep['rollout']}"
        eps_out.append({**{k: v for k, v in ep.items()}, "pair": pid, "episode_id": eid, "partition": part, "grip_events": ev, "contacts_available": contacts_ok,
                        "layer1_relations": {k: {kk: v[kk] for kk in ("ever", "first_stable_step", "at_end")} for k, v in lab["relations"].items()},
                        "recoverability_inference": {k: v.get("recoverability_inference") for k, v in lab["objects"].items() if "recoverability_inference" in v}})
        n_open = 0

        def qtimes(t):
            nxt = next((e["step"] for e in ev if e["step"] > t), None)
            out = []
            for b in preds:
                if b >= t + MIN_LAG and len(out) < 2:
                    out.append((b, "pred"))
            term = ep["closed_by"] == "terminated"           # success terminates the episode: its terminal frame may lag < MIN_LAG
            if len(out) < 2 and last is not None and (last >= t + MIN_LAG or (term and last > t)) and all(last > b for b, _ in out):
                out.append((last, "last" if last >= t + MIN_LAG else "last_terminal_short_lag"))
            return [(q, k, i + 1) for i, (q, k) in enumerate(out[:2]) if nxt is None or q < nxt]

        def pre_frame(t):
            c = [s for s in fr if s < t]
            return max(c) if c else 0

        for e in ev:
            t, arm = e["step"], e["arm"]
            base = {"pair": pid, "episode_id": eid, "partition": part, "task": ep["task"], "seed": ep["seed"], "rollout": ep["rollout"], "source": ep["source"],
                    "episode_success": ep["success"], "event_step": t, "event_arm": arm, "event_kind": e["kind"]}
            if e["kind"] == "open":
                n_open += 1
            specs = []
            if e["kind"] == "close" and ep["task"] != "turn_switch":
                specs.append(("object_acquired", None))
            if e["kind"] == "open" and ep["task"] == "handover_block" and arm == "left" and steps[t]["state"][13] < 0.5:
                specs.append(("object_transferred", None))
            if e["kind"] == "open":
                for R, n in RELATIONS[ep["task"]]:
                    if n_open >= n:
                        specs.append(("relation", R))
            for pred, R in specs:
                for q, qkind, k in qtimes(t):
                    r = recs[q]
                    gt = {"available": True}
                    if pred == "object_acquired":
                        if not contacts_ok:
                            gt = {"available": False, "why": "stack contacts not recorded in M1-B2a (recorder defect)"}
                        else:
                            nxt_open = next((x["step"] for x in ev if x["step"] > t and x["arm"] == arm and x["kind"] == "open"), 10 ** 6)
                            if any(a <= q < b for a, b in held[arm]):
                                gt["state"] = "satisfied"
                            elif any(q < a < nxt_open for a, b in held[arm]):
                                gt.update(state="ambiguous", why="held run starts after the query (slow grasp)")
                            else:
                                gt["state"] = "violated"
                    elif pred == "object_transferred":
                        gt["state"] = "satisfied" if any(a <= q < b for a, b in held["right"]) else "violated"
                    else:
                        rel = LB.relations(ep["task"], r, H)
                        gt["state"] = "satisfied" if rel.get(R) else "violated"
                        m, tg = mover_target(ep["task"], R, r, H)
                        gt["mover_target_xy_m"] = round(float(np.linalg.norm((m - tg)[:2])), 4)
                        gt["oracle_placement_attempt"] = bool(gt["mover_target_xy_m"] < PLACE_RADIUS)
                        st = lab["relations"].get(R, {}).get("first_stable_step")
                        prior = ep["task"] == "stack_blocks_three" and R == "b2_on_b1" and n_open >= 3   # declared: only the earlier relation of the sequential task
                        gt["category"] = "previous_relationship_preserved" if prior and st is not None and st < t else "target_relationship_satisfied"
                    pcat = gt.get("category", pred)
                    Q.append({**base, "qid": f"{eid}|{t}{arm[0]}{e['kind'][0]}|{pred if R is None else R}|q{k}", "predicate": pred if R is None else "relation", "relation": R,
                              "category": pcat, "query_step": q, "query_frame": qkind, "boundaries_after_event": k, "pre_event_frame": pre_frame(t),
                              "instruction": ep["instruction"], "stamp_color": stamp_color(ep["instruction"]) if ep["task"] == "stamp_seal" else None,
                              "frames_dir": f"{ep['rec']}/frames_native", "gt": gt})
        if ep["task"] == "turn_switch":                     # articulation: oracle-event-conditioned only (no runtime completion event)
            name = next(iter(recs[0]["articulations"]))
            links = ("link_0", "link_1", "base")
            first = next((s for s in sorted(recs) if any((c[0] in links) != (c[1] in links) and "table" not in (c[0], c[1]) for c in recs[s]["contacts"])), None)
            if first is not None:
                bs = [b for b in preds if b >= first + MIN_LAG][:2]
                if len(bs) < 2 and last is not None and last >= first + MIN_LAG and last not in bs and all(last > b for b in bs):
                    bs.append(last)
                for k, q in enumerate(bs[:2], 1):
                    rel = LB.relations("turn_switch", recs[q], H)
                    Q.append({"pair": pid, "episode_id": eid, "partition": part, "task": ep["task"], "seed": ep["seed"], "rollout": ep["rollout"], "source": ep["source"],
                              "episode_success": ep["success"], "event_step": first, "event_arm": None, "event_kind": "oracle_first_robot_switch_contact",
                              "qid": f"{eid}|{first}oracle|switched|q{k}", "predicate": "articulation_changed", "relation": "switched", "category": "articulation_changed",
                              "query_step": q, "query_frame": "last" if q == last and q not in preds else "pred", "boundaries_after_event": k, "pre_event_frame": pre_frame(first),
                              "instruction": ep["instruction"], "stamp_color": None, "frames_dir": f"{ep['rec']}/frames_native",
                              "gt": {"available": True, "state": "satisfied" if rel.get("switched") else "violated", "oracle_event": True}})
    json.dump({"note": "SCALE001-M1-C queries; 'gt' is privileged, evaluation-only and is never passed to a runtime method", "episodes": eps_out, "queries": Q}, open(out_path, "w"), indent=0)
    print("episodes", len(eps_out), "queries", len(Q))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "build":
        build(sys.argv[2])
    else:
        sys.exit(__doc__)
