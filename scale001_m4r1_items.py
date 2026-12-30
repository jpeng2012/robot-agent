#!/usr/bin/env python3
"""SCALE001-M4-R1 acquisition-item builder (CPU; trusted harness side). Builds constructed-scene items for the scorer
(scale001_m4r1_scorer.py) and the oracle feasibility probe (scale001_m4r1_scenes.py feasibility) from RECORDED rollouts.

  policy-venv/bin/python scale001_m4r1_items.py build <facts.json> <out.json> <source_tag>
      facts.json = output of scale001_m4r1_cpu.py (existing / headroom); every episode with a privileged record

Item kinds (docs/scale001/m4r1/acquisition_experience.md):
  natural_disrupted   a failed rollout's state at the FIRST runtime trigger at or after the loss of b2_on_b1
                      (unstacked there): recorded commanded joints + recorded block poses (simulator truth, used ONLY to
                      construct the scene) + the rollout's own runtime history up to that trigger
  intact              a rollout's state at the trigger after release 2 where b2_on_b1 holds (abstention control)
  constructed_disrupted  an intact item with block2 moved off block1 by a DECLARED displacement: radius 0.06-0.10 m,
                      direction and yaw from sha256('scale001-m4r1|construct|<source>|<seed>'), z = 0.765 (on the table);
                      rejected if within 0.06 m of block3's xy or outside the reach box (then the next hash draw, max 8)
The history given to a candidate is the rollout's runtime record up to the trigger (instruction, commanded action /
joint trace, gripper events, trigger); for a constructed item the history is the intact rollout's (the displacement
happened after it). Never in an item's candidate-facing part: object poses, labels, outcome."""
import hashlib
import json
import math
import os
import sys

import numpy as np

OUT = "/home/user/workspace/robot_policy/external/scale001/out"
REACH = ((-0.35, 0.35), (-0.25, 0.25))


def _steps(ep):
    return [json.loads(l) for l in open(f"{OUT}/{ep}/steps.jsonl")]


def _priv_at(ep, step):
    import scale001_m4r1_cpu as CPU
    rows = [json.loads(l) for l in open(CPU._priv(f"{OUT}/{ep}"))]
    hdr = rows[0]
    ent = CPU._pj(hdr["task_attribute_entities"])
    r = next(x for x in rows[1:] if x.get("step") == step and x.get("objects"))
    obj = CPU._pj(r["objects"])
    return {b: [round(float(v), 6) for v in obj[ent[b]][:7]] for b in ("block1", "block2", "block3")}


def _base(ep, trig, kind, src):
    st = _steps(ep)
    summ = json.load(open(f"{OUT}/{ep}/summary.json"))
    T = trig["trigger_step"]
    S = {s["step"]: s for s in st}
    trace = {"step": [s["step"] for s in st if 1 <= s["step"] <= T], "action": [s["action"] for s in st if 1 <= s["step"] <= T],
             "joint_cmd": [s["state"] for s in st if 1 <= s["step"] <= T]}
    return {"id": f"{src}/{summ['seed']}/{hashlib.sha256(ep.encode()).hexdigest()[:6]}/{kind}", "kind": "disrupted" if "disrupted" in kind else "intact", "item_kind": kind, "seed": int(summ["seed"]), "episode": ep,
            "instruction": summ["instruction"], "joint_cmd": S[T]["state"], "blocks": _priv_at(ep, T), "trace": trace,
            "events": [g for g in summ["grip_events"] if g["step"] <= T], "trigger": {k: trig[k] for k in ("release_step", "trigger_step", "release_index")},
            "top": "block2", "base": "block1"}


def _construct(item, src):
    b1, b3 = np.asarray(item["blocks"]["block1"][:2]), np.asarray(item["blocks"]["block3"][:2])
    for k in range(8):
        h = hashlib.sha256(f"scale001-m4r1|construct|{src}|{item['seed']}|{k}".encode()).digest()
        u = [int.from_bytes(h[i:i + 4], "big") / 2 ** 32 for i in (0, 4, 8)]
        r, th, yaw = 0.06 + 0.04 * u[0], 2 * math.pi * u[1], math.pi / 2 * u[2]
        xy = b1 + r * np.array([math.cos(th), math.sin(th)])
        if np.linalg.norm(xy - b3) < 0.06 or not (REACH[0][0] <= xy[0] <= REACH[0][1] and REACH[1][0] <= xy[1] <= REACH[1][1]):
            continue
        it = json.loads(json.dumps(item))
        it.update(id=item["id"].replace("/intact", "/constructed_disrupted"), kind="disrupted", item_kind="constructed_disrupted",
                  construction={"radius_m": round(r, 4), "direction_rad": round(th, 4), "yaw_rad": round(yaw, 4), "draw": k})
        it["blocks"]["block2"] = [round(float(xy[0]), 6), round(float(xy[1]), 6), 0.765, round(math.cos(yaw / 2), 6), 0.0, 0.0, round(math.sin(yaw / 2), 6)]
        return it
    return None


def build(facts, out, src):
    F = json.load(open(facts))
    items = []
    for r in F["episodes"]:
        if "error" in r:
            continue
        if r.get("failure_class") == "disruption":
            t = r["disruption"]["first_trigger_at_or_after_loss"]
            if t and t.get("unstacked_at_trigger") and r.get("physically_recoverable") == "recoverable":
                items.append(_base(r["episode"], t, "natural_disrupted", src))
        t2 = next((t for t in r["triggers"] if t["release_index"] == 2 and t.get("stacked_at_trigger")), None)
        if t2:
            it = _base(r["episode"], t2, "intact", src)
            items.append(it)
            c = _construct(it, src)
            if c:
                items.append(c)
    order = {"natural_disrupted": 0, "constructed_disrupted": 1, "intact": 2}
    items.sort(key=lambda i: (order[i["item_kind"]], i["seed"], i["id"]))
    n = {}
    for i in items:
        p = {"natural_disrupted": "n", "constructed_disrupted": "c", "intact": "i"}[i["item_kind"]]
        n[p] = n.get(p, 0) + 1
        i["opaque"] = f"acq/{p}{n[p]:02d}"
    json.dump({"source": facts, "source_tag": src, "n": {k: sum(i["item_kind"] == k for i in items) for k in order}, "items": items}, open(out, "w"))
    print(json.dumps({"n": {k: sum(i["item_kind"] == k for i in items) for k in order}, "ids": [i["id"] for i in items]}))


FIXTURE = '''# SCALE001-M4-R1 SCORER POSITIVE-CONTROL FIXTURE (trusted test input; NOT a provider, NOT a candidate, never shown to a
# coding agent): replays the commanded actions of the ORACLE-assisted feasibility trial on item {item} (privileged
# poses were used to compute them). Used only to check that the scorer's construction + labels register a restoration.
import numpy as np
ACTIONS = np.asarray({actions!r}, dtype=np.float64)


class RecoveryCapability:
    def reset(self, instruction, history):
        self.i = 0

    def step(self, observation, remaining_budget):
        if self.i >= len(ACTIONS):
            return {{"actions": None, "status": "completed", "evidence": "fixture replay done"}}
        k = min(50, remaining_budget, len(ACTIONS) - self.i)
        a = ACTIONS[self.i:self.i + k]
        self.i += k
        return {{"actions": a, "status": "continue", "evidence": "fixture replay"}}
'''


def fixtures(feas_jsonl, out_dir):
    """One replay fixture per oracle trial at 0 mm offset that placed the block (its recorded commanded actions)."""
    os.makedirs(out_dir, exist_ok=True)
    made = []
    for r in map(json.loads, open(feas_jsonl)):
        if r.get("offset_mm") == 0 and r.get("placed") and r.get("actions"):
            name = "fx_" + hashlib.sha256(r["item"].encode()).hexdigest()[:8] + ".py"
            open(os.path.join(out_dir, name), "w").write(FIXTURE.format(item=r["item"], actions=r["actions"]))
            made.append({"item": r["item"], "fixture": name, "n_actions": len(r["actions"])})
    json.dump(made, open(os.path.join(out_dir, "index.json"), "w"), indent=1)
    print(json.dumps(made))


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if len(sys.argv) == 5 and sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3], sys.argv[4])
    elif len(sys.argv) == 4 and sys.argv[1] == "fixtures":
        fixtures(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
