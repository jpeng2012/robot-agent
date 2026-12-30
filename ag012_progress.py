#!/usr/bin/env python3
"""AG012: task progress and physical effect of every D1 skill request, from the replayed states (zero API).

  uv run python ag012_progress.py <states.jsonl> <out.json>

Definitions (computed, not judged):
  invocation       the skill's own status: completed, failed (no way to move was found; nothing happened), invalid
  block moved      the target block's pose changed by more than 1 cm or 0.05 rad, or its in_shelf flag changed
  pick held        a completed pick after which the SAME block is moved by a later action before the next completed pick
                   (inferred from the consequence: the observation has no "holding" field)
  pick empty       a completed pick that is not followed by any movement of that block before the next completed pick
  productive       an action after which more blocks are stored than before; regressive: fewer
  repeat           the same skill, block and parameters (3 decimals) as an earlier request in the episode that changed no block
Not classified here: whether the model had a strategy. That needs the transcripts and is discussed in prose."""
import json
import math
import sys


def moved(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1]) > 0.01 or abs((a[2] - b[2] + math.pi) % (2 * math.pi) - math.pi) > 0.05 or a[3] != b[3]


def episode(rec):
    start, acts = rec["start"], rec["after"]
    prev, traj, n = start, [start["stored"]], len(acts)
    c = {"requests": n, "invalid": 0, "failed": 0, "completed": 0, "completed_block_moved": 0, "completed_no_block_moved": 0, "picks_completed": 0, "picks_held": 0, "picks_empty": 0,
         "places_completed": 0, "places_moved_block": 0, "places_no_effect": 0, "productive": 0, "regressive": 0, "repeats_of_ineffective": 0}
    any_moved, seen = [], {}
    for a in acts:
        s, blk = a["state"], a["action"]["objects"][1] if len(a["action"].get("objects") or []) > 1 else None
        mv = [k for k in s["blocks"] if moved(prev["blocks"][k], s["blocks"][k])]
        any_moved.append(mv)
        key = (a["action"]["skill"], blk, tuple(round(float(p), 3) for p in a["action"]["params"])) if a["status"] != "invalid" else None
        if key in seen and not seen[key]:
            c["repeats_of_ineffective"] += 1
        if a["status"] == "invalid":
            c["invalid"] += 1
        elif a["status"] == "failed":
            c["failed"] += 1
        else:
            c["completed"] += 1
            c["completed_block_moved" if mv else "completed_no_block_moved"] += 1
            if a["action"]["skill"].startswith("place"):
                c["places_completed"] += 1
                c["places_moved_block" if blk in mv else "places_no_effect"] += 1
        if key is not None:
            seen[key] = seen.get(key, False) or bool(mv)
        c["productive"] += s["stored"] > prev["stored"]
        c["regressive"] += s["stored"] < prev["stored"]
        traj.append(s["stored"])
        prev = s
    for i, a in enumerate(acts):                                   # picks: held or empty, by what happens to the block afterwards
        if a["status"] == "completed" and a["action"]["skill"].startswith("pick"):
            c["picks_completed"] += 1
            blk = a["action"]["objects"][1]
            held = blk in any_moved[i]
            for j in range(i + 1, n):
                if acts[j]["status"] == "completed" and acts[j]["action"]["skill"].startswith("pick"):
                    break
                if blk in any_moved[j]:
                    held = True
                    break
            c["picks_held" if held else "picks_empty"] += 1
    init = [k for k, v in start["blocks"].items() if v[3]]
    removed = [k for k in init if any(not a["state"]["blocks"][k][3] for a in acts)]
    final = acts[-1]["state"] if acts else start
    first_gain = next((i + 1 for i, t in enumerate(traj[1:]) if t > traj[0]), None)
    return {"size": rec["size"], "seed": rec["seed"], "stored_start": traj[0], "stored_max": max(traj), "stored_min": min(traj), "stored_final": traj[-1], "request_of_first_net_gain": first_gain,
            "request_of_maximum": traj.index(max(traj)), "initially_stored": len(init), "initially_stored_removed_at_some_point": len(removed), "of_those_back_at_the_end": sum(1 for k in removed if final["blocks"][k][3]),
            "blocks_never_moved": sum(1 for k in start["blocks"] if not any(k in m for m in any_moved)), **c, "trajectory": traj}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    eps = [episode(json.loads(x)) for x in open(sys.argv[1]) if json.loads(x).get("reproduced")]
    keys = [k for k in eps[0] if isinstance(eps[0][k], int) and k not in ("size", "seed", "stored_start", "stored_max", "stored_min", "stored_final", "request_of_first_net_gain", "request_of_maximum", "initially_stored")]
    tot = {str(n): {k: sum(e[k] for e in eps if n in (None, e["size"])) for k in keys} for n in (3, 7)}
    tot["all"] = {k: sum(e[k] for e in eps) for k in keys}
    json.dump({"definitions": __doc__, "episodes": eps, "totals": tot}, open(sys.argv[2], "w"), indent=1)
    for e in eps:
        print({k: v for k, v in e.items() if k != "trajectory"})
    print(json.dumps(tot))
