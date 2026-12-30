#!/usr/bin/env python3
"""SCALE001-M3-R0 functional labels (EVALUATION ONLY) for capability executions; demonstration on the M3 acquisition
tests (b_test1_v2, b_test2_v3).

  python3 scale001_m3r0_functional.py <out.json>

For every capability invocation, from the evaluation-only privileged recorder (never an input to a capability):
  object_moved_m        displacement of the mug between invocation start and end (robot motion alone does not count)
  grasped               mug in contact with BOTH finger links of one gripper at some step under the capability
  lifted                grasped and mug z > table contact height + 3 cm at some step under the capability
  hook_distance_delta_m change in distance between the mug's functional (handle) point and the rack hook point
  engaged_at_end        M2 relation oracle input: mug-rack contact and mug off the table at the invocation end
Also, after the handoff (policy only): the same quantities to the episode end, so a capability that merely returns
control is credited with nothing it did not cause. Labels are coarse booleans/deltas meant for scoring and for
bucketed feedback; poses are never reported to a coding agent."""
import json
import glob
import sys

import numpy as np

OUT = "/home/user/workspace/robot_policy/external/scale001/out/m3"
FINGERS = {"left": ("fl_link7", "fl_link8"), "right": ("fr_link7", "fr_link8")}


def labels(P, s0, s1):
    steps = [s for s in range(s0, s1 + 1) if s in P]
    if not steps:
        return None
    a, b = P[steps[0]], P[steps[-1]]
    mug = lambda r: np.asarray(r["objects"]["039_mug"][:3])  # noqa: E731
    hook = lambda r: np.linalg.norm(np.asarray(r["functional_points"]["mug"][0]) - np.asarray(r["functional_points"]["rack"][0]))  # noqa: E731
    grasp = lambda r: any(all(any(set(c[:2]) == {"039_mug", f} for c in r["contacts"]) for f in fs) for fs in FINGERS.values())  # noqa: E731
    gr = [s for s in steps if grasp(P[s])]
    z0 = min(mug(P[s])[2] for s in steps)
    return {"steps": len(steps), "object_moved_m": round(float(np.linalg.norm(mug(b) - mug(a))), 3), "grasped": bool(gr),
            "lifted": any(mug(P[s])[2] > z0 + 0.03 for s in gr), "hook_distance_delta_m": round(float(hook(b) - hook(a)), 3),
            "engaged_at_end": any("040_rack" in c[:2] and "039_mug" in c[:2] for c in b["contacts"]) and not any(set(c[:2]) == {"039_mug", "table"} for c in b["contacts"]),
            "success_at_end": bool(b.get("is_success"))}


def main(out):
    res = []
    for label in ("b_test1_v2", "b_test2_v3"):
        eps = [json.loads(l) for l in open(f"{OUT}/{label}/record/episodes.jsonl")]
        for e in eps:
            f = glob.glob(f"{OUT}/{label}/privileged/priv_*seed{e['seed']}_ep{e['episode']:02d}.jsonl")[0]
            P = {r["step"]: r for r in map(json.loads, open(f)) if r.get("step") is not None}
            for inv in e["capability"]["invocations"]:
                s0 = inv["trigger_step"]
                s1 = s0 + inv["steps"]
                nxt = [i["trigger_step"] for i in e["capability"]["invocations"] if i["trigger_step"] > s0]
                res.append({"run": label, "case": e["plan"]["rollout"], "invocation": inv.get("end"), "under_capability": labels(P, s0, s1),
                            "after_handoff_until_next_or_end": labels(P, s1, (nxt[0] if nxt else e["steps"]))})
    agg = {k: sum(bool(r["under_capability"] and r["under_capability"][k]) for r in res) for k in ("grasped", "lifted", "engaged_at_end")}
    agg["object_moved_gt_2cm"] = sum(bool(r["under_capability"] and r["under_capability"]["object_moved_m"] > 0.02) for r in res)
    agg_after = {k: sum(bool(r["after_handoff_until_next_or_end"] and r["after_handoff_until_next_or_end"][k]) for r in res) for k in ("grasped", "lifted", "engaged_at_end")}
    json.dump({"invocations": len(res), "under_capability": agg, "after_handoff": agg_after, "rows": res}, open(out, "w"), indent=1)
    print(json.dumps({"invocations": len(res), "under_capability": agg, "after_handoff": agg_after}, indent=1))
    for r in res:
        print(r["case"], r["invocation"], r["under_capability"], "| after:", r["after_handoff_until_next_or_end"])


if __name__ == "__main__":
    main(sys.argv[1])
