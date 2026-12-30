"""CPU only: how close does the arm come to the kitchen when the SCRIPTED controllers make the motions registered for each scene?

  python start_motion.py        reads out/att4_p2b_start and the records of attempt 1, writes start_motion.json

The hand's path comes from the production code on the kinematic stand-in (tests/p2b_standin.py: no kitchen, no physics step); the arm's joints along it from the null-space law of
the real controller (start_alternatives.drift); the distances from the captured kitchens. First compared with the three recorded scenes. A prediction of distances only: whether a
grasp or a placement would succeed is not asked, not recorded and not used. The learned skill's paths cannot be predicted this way."""
import contextlib
import copy
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[5] / "tests")]
import start_alternatives as A  # noqa: E402

B, S, V = A.B, A.S, A.V
ARMS = {"alone": ["cell:scripted:full:true", "cell:scripted:narrow:shifted"], "holder": ["alone", "narrow"], "blocks": ["alone", "clear"], "roomy": ["alone", "open"]}


def paths(scene, kind, arm):
    """Hand poses in the skill frame, one per control step from the first settling step on, of one stand-in trial."""
    import p1a_pilot  # noqa: F401
    import p2_safe as SF
    import p2b_standin as Z
    import v2_f049_worker as H
    from _pytest.monkeypatch import MonkeyPatch
    mp, d = MonkeyPatch(), Path(tempfile.mkdtemp())
    x = {"kind": kind, "scene": scene}
    j = {"job": 0 if kind == "alone" else 1, "key": f"{kind}_{scene['seed']}", "kind": kind, "scenes": [x]}
    alone = arm.startswith(("alone", "cell"))
    e = {"job": j["job"], "key": j["key"], "kind": kind, "arm": arm, "repeat": 1, "look": 1, "seed": scene["seed"], "world": "alone" if alone else "scene", "objects": [S.TARGET] if alone else list(S.OBJECTS[kind]), "path": f"{j['key']}|{arm}|1"}
    try:
        mp.setattr(B, "OUT", d)
        mp.setattr(B, "expected", lambda: [e])
        with Z.standin(mp), B.recording("w00") as rec, SF.forward([]) as watch:
            B.register(scene.get("pocket_m"))
            Sim = B.sim_class()
            sims = {True: Sim([S.TARGET]), **({} if kind == "alone" else {False: Sim(list(S.OBJECTS[kind]))})}
            c = H._controllers("w00", True)[:3]
            B.play(j, sims, {True: c, False: c}, S.Boxes(), H.move, rec, lambda r: None, None, watch)
        z, st = next(iter(V.paths(d, 0)[0].values()))
        W, t = np.array(st["world_to_skill"]["R"]), np.array(st["world_to_skill"]["t"])
        return [(W @ p + t, W @ R.reshape(3, 3)) for p, R in zip(z["grip_pos"], z["grip_mat"])]
    finally:
        mp.undo()


def main():
    alt = json.loads((HERE / "start_alternatives.json").read_text())
    rows = {r["configuration"]: r for r in map(json.loads, (A.OUT / "starts.jsonl").read_text().splitlines()) if "configuration" in r}
    rec, out = A.recorded(), {"schema": "att4.start.motion.v1", "compared_with_the_record": {}, "predicted": {}}
    for x in B.selected():
        kind, s = x["kind"], copy.deepcopy(x["scene"])
        seed, a = s["seed"], A.Arm(rows[f"{s['seed']}|{'alone' if x['kind'] == 'alone' else 'scene'}"])
        G, _ = A.above(a)
        q0, shifted = np.array(a.r["q_rad"]), str(seed) in alt["rule_B"]
        if shifted:
            s["start"]["pos"] = alt["rule_B"][str(seed)]["new_start_pos"]
            q0 = np.array(alt["rule_B"][str(seed)]["tried"][-1]["q_rad"])
        for arm in ARMS[kind]:
            P = [a.world(*w) for w in paths(s, kind, arm)]
            low = A.closest(a, A.drift(a, q0, [P[0], *P]), G)
            out["predicted"][f"{seed}|{arm}"] = {"kind": kind, "start_shifted": shifted, "steps": len(P), "start_mm": round(1000 * a.state(q0)["kitchen_m"], 1), **low}
            label = f"alone|{arm}|{seed - 760000 + 1}"
            if label in rec:
                z = rec[label][0]
                out["compared_with_the_record"][label] = {"predicted_mm": low["mm"], "recorded_mm": A.closest(a, z["qpos_arm"], G)["mm"]}
            print(seed, arm, json.dumps(out["predicted"][f"{seed}|{arm}"]), json.dumps(out["compared_with_the_record"].get(label)), flush=True)
    (HERE / "start_motion.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    with contextlib.suppress(BrokenPipeError):
        main()
