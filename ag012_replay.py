#!/usr/bin/env python3
"""AG012: replay of the recorded D1 skill sequences to recover the physical state after every action (zero API).

The pilot's traces record each action, its status and its steps, but not the scene after it. The simulator is
deterministic for these scenes, so the recorded actions are executed again from the same reset and the state after each
one is written down. A replay is accepted only if every action returns the recorded status and step count; otherwise
the episode is marked as not reproduced and is not analysed. Nothing here changes a pilot record.

  uv run python ag012_replay.py <pilot_dir> <out_name>      e.g. traces/ag012/pilot replay"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag012_direct as D  # noqa: E402


def state(obs):
    o = obs["objects"]
    return {"stored": sum(1 for v in o.values() if v.get("in_shelf")), "blocks": {k: [round(v["x"], 4), round(v["y"], 4), round(v["theta"], 4), bool(v["in_shelf"])] for k, v in o.items() if k.startswith("block")},
            "robot": [round(o["robot"][k], 4) for k in ("x", "y", "theta", "arm_joint", "vacuum")], "steps_used": obs["steps_used"], "goal_met": obs["goal_met"]}


def main(pilot_dir, name):
    rows = [json.loads(x) for x in (Path(pilot_dir) / "rows.jsonl").read_text().splitlines()]
    out = D.OUT.parent / Path(pilot_dir).parent.name / name
    out.mkdir(parents=True, exist_ok=True)
    srv = D.Server(out / "server.jsonl", D.PILOT_RANGE)
    try:
        with open(out / "states.jsonl", "w") as f:
            for r in rows:
                if not r.get("executed"):
                    continue
                obs = srv.call("reset", family=D.FAMILY, size=r["size"], seed=r["seed"])
                rec, ok = {"size": r["size"], "seed": r["seed"], "start": state(obs), "after": []}, True
                for a in r["skill_log"]:
                    if a["status"] == "invalid":
                        rec["after"].append({"action": a["action"], "status": "invalid", "state": rec["after"][-1]["state"] if rec["after"] else rec["start"]})
                        continue
                    x = srv.call("execute_action", action=a["action"])
                    ok = ok and x.get("status") == a["status"] and x.get("steps") == a["steps"]
                    rec["after"].append({"action": a["action"], "status": x.get("status"), "steps": x.get("steps"), "state": state(x["observation"])})
                rec["reproduced"] = bool(ok and (not rec["after"] or rec["after"][-1]["state"]["stored"] == r["blocks_in_shelf"]))
                f.write(json.dumps(rec) + "\n")
                print(r["size"], r["seed"], "reproduced", rec["reproduced"], "actions", len(rec["after"]), "stored", rec["start"]["stored"], "->", rec["after"][-1]["state"]["stored"] if rec["after"] else None, "max", max([s["state"]["stored"] for s in rec["after"]] + [rec["start"]["stored"]]), flush=True)
    finally:
        srv.close()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
