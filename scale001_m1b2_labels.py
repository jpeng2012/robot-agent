#!/usr/bin/env python3
"""SCALE001-M1-B2a offline subgoal labeller (RETROSPECTIVE, EVALUATION-ONLY; frozen before the declared episodes).

Reads one episode's privileged record (priv_<task>_seed<seed>.jsonl, simulator truth) and its runtime steps.jsonl
(for the COMMANDED gripper values only) and writes a timeline of generic predicates. These labels may use future
frames (they are retrospective ground truth for analysis); they are never runtime inputs and define no success
criterion: the episode outcome remains the evaluator's success flag.

Generic predicates (constants declared here, fixed before execution, not tuned on outcomes):
  finger_contact(o, arm)  a recorded contact between o and a finger link of arm
  lifted(o)               o's z above its reset z by more than LIFT_M
  held(o, arm)            finger_contact and lifted, for at least SUSTAIN consecutive steps (run start = acquired); the
                          run ends when the enclosing finger-contact run ends (gaps of <= GAP steps bridged), so an
                          object set down before the gripper opens is still held until contact ends
  object_acquired         start of a held run
  object_released         end of a held run with the arm's commanded gripper open (>= 0.5) within SUSTAIN steps
                          before or after the end
  object_lost             end of a held run while the arm's gripper stays commanded closed (retention failure)
  object_transferred      handover_block: held by right after held by left with no table contact in between
  at_rest(o)              max per-step displacement over the last REST_WIN steps below REST_M
  relation(task)          the task's OWN check_success geometry with its gripper terms removed (same tolerances):
                          hanging_mug engaged, handover_block on_target, turn_switch switched,
                          place_empty_cup on_coaster, stack_blocks_three b2_on_b1 / b3_on_b2, stamp_seal aligned
  relation_lost           a relation that held at rest for SUSTAIN steps and later stops holding (previous subgoal
                          not preserved)
  recoverability          INFERENCE from the final object state: 'object off the table' (z < OFF_TABLE_Z) ->
                          'irreversible in this episode'; at rest on the table inside REACH_BOX -> 'plausibly
                          recoverable'; otherwise 'unknown'

  python scale001_m1b2_labels.py <priv.jsonl> <steps.jsonl> <out.json>"""
import json
import sys

import numpy as np

LIFT_M, SUSTAIN, REST_WIN, REST_M, GAP = 0.02, 5, 10, 0.001, 2
OFF_TABLE_Z, REACH_BOX = 0.70, ((-0.40, 0.40), (-0.30, 0.30))
OBJECTS = {"hanging_mug": ["mug"], "handover_block": ["box"], "turn_switch": [], "place_empty_cup": ["cup"], "stack_blocks_three": ["block1", "block2", "block3"], "stamp_seal": ["seal"]}


def relations(task, r, H):
    """Task's own success geometry without gripper terms; dict name -> bool or None if unavailable."""
    fp, ob, at = r["functional_points"], r["objects"], H["task_attribute_entities"]
    p = lambda attr: np.asarray(ob[at[attr]][:3])  # noqa: E731
    try:
        if task == "hanging_mug":
            m, rk = np.asarray(fp["mug"][0]), np.asarray(fp["rack"][0])
            mid = (p("rack") + rk) / 2
            return {"engaged": bool(np.all(np.abs((m - mid)[:2]) < 0.02) and m[2] > 0.86)}
        if task == "handover_block":
            b, t = np.asarray(fp["box"][0]), np.asarray(fp["target_box"][1])
            return {"on_target": bool(np.all(np.abs(b[:2] - t[:2]) < 0.03) and abs(b[2] - t[2]) < 0.01)}
        if task == "turn_switch":
            (name, a), = r["articulations"].items()
            lim = next(x for x in H["articulations"] if x["name"] == name)["limits"][0]
            return {"switched": bool(a["qpos"][0] >= lim[1] - 0.05)}
        if task == "place_empty_cup":
            c, k = np.asarray(fp["cup"][0]), np.asarray(fp["coaster"][0])
            return {"on_coaster": bool(np.sum((c[:2] - k[:2]) ** 2) < 0.035 ** 2 and abs(c[2] - k[2]) < 0.015)}
        if task == "stack_blocks_three":
            b1, b2, b3 = p("block1"), p("block2"), p("block3")
            eps = np.array([0.025, 0.025, 0.012])
            on = lambda u, l: bool(np.all(np.abs(u - np.array([l[0], l[1], l[2] + 0.05])) < eps))  # noqa: E731
            return {"b2_on_b1": on(b2, b1), "b3_on_b2": on(b3, b2)}
        if task == "stamp_seal":
            s, t = p("seal"), np.asarray(H["static_task_attributes"]["target_pose"][:3])
            return {"aligned": bool(np.all(np.abs(s[:2] - t[:2]) < 0.01))}
    except (KeyError, StopIteration, ValueError):
        return {}
    return {}


def runs(mask):
    out, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def label(priv_path, steps_path):
    L = [json.loads(l) for l in open(priv_path)]
    H, recs = L[0], [x for x in L[1:] if "step" in x]
    task = H["task"]
    S = {s["step"]: s for s in map(json.loads, open(steps_path))}
    grip = {arm: np.array([S.get(r["step"], {}).get("state", [None] * 14)[i] if S.get(r["step"]) else np.nan for r in recs], dtype=float) for arm, i in (("left", 6), ("right", 13))}
    fl, at = H["finger_links"], H["task_attribute_entities"]
    n = len(recs)
    out = {"task": task, "seed": H["seed"], "steps": n - 1, "retrospective": True, "evaluation_only": True, "constants": {"GAP": GAP, "LIFT_M": LIFT_M, "SUSTAIN": SUSTAIN, "REST_WIN": REST_WIN, "REST_M": REST_M, "OFF_TABLE_Z": OFF_TABLE_Z, "REACH_BOX": REACH_BOX},
           "events": [], "objects": {}, "relations": {}}
    for attr in OBJECTS[task]:
        key = at.get(attr)
        if key is None:
            continue
        pos = np.array([r["objects"][key][:3] for r in recs])
        z0 = pos[0, 2]
        disp = np.r_[0, np.linalg.norm(np.diff(pos, axis=0), axis=1)]
        rest = np.array([disp[max(0, i - REST_WIN + 1):i + 1].max() < REST_M for i in range(n)])
        table = np.array([any({c[0], c[1]} == {key, "table"} for c in r["contacts"]) for r in recs])
        info = {"entity": key, "z_reset": round(float(z0), 4)}
        held_runs = {}
        for arm in ("left", "right"):
            fc = np.array([any((c[0] == key and c[1] in fl[arm]) or (c[1] == key and c[0] in fl[arm]) for c in r["contacts"]) for r in recs])
            held = fc & (pos[:, 2] - z0 > LIFT_M)
            rr = [x for x in runs(held) if x[1] - x[0] + 1 >= SUSTAIN]
            fcg = fc.copy()                                   # finger contact with gaps of <= GAP steps bridged
            for a, b in zip(*[iter([i for x in runs(~fc) for i in x])] * 2):
                if 0 < a and b < n - 1 and b - a + 1 <= GAP:
                    fcg[a:b + 1] = True
            crs = runs(fcg)
            ends, seen = [], set()
            for a, b in rr:                                   # a held run ends when its finger-contact run ends
                cb = next((y for x, y in crs if x <= a <= y), b)
                if cb in seen:
                    continue
                seen.add(cb)
                ends.append((a, cb))
            held_runs[arm] = ends
            for a, b in ends:
                out["events"].append({"step": a, "predicate": "object_acquired", "object": attr, "arm": arm})
                if b >= n - 1:
                    continue
                g = grip[arm][max(0, b - SUSTAIN):min(n, b + SUSTAIN + 1)]
                kind = "object_released" if np.nanmax(g) >= 0.5 else "object_lost"
                out["events"].append({"step": b + 1, "predicate": kind, "object": attr, "arm": arm, "lifted_at_end": bool(pos[b, 2] - z0 > LIFT_M)})
        if task == "handover_block" and held_runs["left"] and held_runs["right"]:
            la = held_runs["left"][0][0]
            ra = next((a for a, _ in held_runs["right"] if a > la), None)
            if ra is not None:
                out["events"].append({"step": ra, "predicate": "object_transferred", "object": attr, "from": "left", "to": "right", "table_contact_between": bool(table[la:ra].any())})
        fin = pos[-1]
        rec = ("irreversible in this episode (object off the table)" if fin[2] < OFF_TABLE_Z else
               "plausibly recoverable (at rest on the table inside the reach box)" if rest[-1] and REACH_BOX[0][0] < fin[0] < REACH_BOX[0][1] and REACH_BOX[1][0] < fin[1] < REACH_BOX[1][1] else "unknown")
        info.update(final_pos=[round(float(v), 4) for v in fin], final_at_rest=bool(rest[-1]), final_table_contact=bool(table[-1]), recoverability_inference=rec)
        out["objects"][attr] = info
    rel = [relations(task, r, H) for r in recs]
    for name in sorted({k for d in rel for k in d}):
        m = np.array([d.get(name, False) for d in rel])
        rr = runs(m)
        first_stable = next((a for a, b in rr if b - a + 1 >= SUSTAIN), None)
        out["relations"][name] = {"ever": bool(m.any()), "first_step": rr[0][0] if rr else None, "first_stable_step": first_stable, "at_end": bool(m[-1]), "runs": rr[:20]}
        if first_stable is not None and not m[-1]:
            lost = next(b + 1 for a, b in rr if a >= first_stable and b < n - 1)
            out["events"].append({"step": int(lost), "predicate": "relation_lost", "relation": name})
        if rr:
            out["events"].append({"step": rr[0][0], "predicate": "relation_on", "relation": name})
    if task == "turn_switch" and recs[0]["articulations"]:
        (name, _), = recs[0]["articulations"].items()
        q = np.array([r["articulations"][name]["qpos"][0] for r in recs])
        lim = next(x for x in H["articulations"] if x["name"] == name)["limits"][0]
        out["objects"]["switch"] = {"qpos_reset": round(float(q[0]), 4), "qpos_max": round(float(q.max()), 4), "qpos_end": round(float(q[-1]), 4), "limits": lim,
                                    "first_change_step": int(np.argmax(np.abs(q - q[0]) > 0.01)) if (np.abs(q - q[0]) > 0.01).any() else None,
                                    "contact_steps_with_robot": int(sum(any((c[0] in ("link_0", "link_1", "base")) != (c[1] in ("link_0", "link_1", "base")) and "table" not in (c[0], c[1]) for c in r["contacts"]) for r in recs))}
    out["events"].sort(key=lambda e: e["step"])
    out["evaluator_success_seen"] = any(r.get("is_success") for r in recs)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    json.dump(label(sys.argv[1], sys.argv[2]), open(sys.argv[3], "w"), indent=1)
