"""V2-F065 phase 1 probe (development, harness; python v2_f065_probe.py <out.json> <first> <last>, tasks traces/v2/f064/tasks/new.json): the same scene with one box physically a quarter turn from the yaw the
task states. The observer is the unchanged baseline and is given the unchanged task."""
import copy, json, sys
import numpy as np
sys.path.insert(0, ".")
import v2_f052_study  # noqa
import v2_f055_worker as W55, v2_f057_worker as W57, v2_f063_observer as X63, v2_f064_study as S
F52 = W57.F52
tasks = json.load(open("traces/v2/f064/tasks/new.json"))[int(sys.argv[2]):int(sys.argv[3])]
sims, out = {}, []
def look(sim, t_sim, t_task, level):
    W57._restore(sim); sim.set_geometry(None); sim.refresh_object_input = False
    r0 = F52.reset(sim, t_sim); sim.look_id = 0
    if not r0["valid"]:
        return None
    vo = X63.Contained(W55.Camera(sim, level, t_task["seed"]), t_task)
    res = []
    for _ in range(2):
        sim.new_look()
        st, rec = vo.look()
        row = {"returned": st is not None, "why": rec.get("why_abstain"), "objects": []}
        for i, o in enumerate(vo.objs):
            p, R = sim.true_pose(o)
            c = ((rec.get("objects") or [{}] * vo.n)[i] or {}).get("cluster")
            row["objects"].append({"object": o, "status": ((rec.get("objects") or [{}] * vo.n)[i] or {}).get("status"), "true_yaw": float(np.arctan2(R[1, 0], R[0, 0])), "true_R": np.asarray(R).round(6).tolist(), "estimate": None if vo.est[i] is None else list(vo.est[i]),
                                   "goal_yaw": vo.goal_yaw[i], "period": None if not vo.period else vo.period[i], "fit_yaw": None if c is None else c["rect_yaw"], "fit_half": None if c is None else c["rect_half"],
                                   "appearance": None if c is None else np.asarray(c.get("appearance")).tolist(), "points": None if c is None else c["points"]})
        res.append(row)
    return res
for t in tasks:
    sim = W55._sim_for(t, sims)
    for level in ("clean", "nominal"):
        base = look(sim, t, t, level)
        for i, o in enumerate(t["objects"]):
            if W55.M.SHAPE[o] == "cylinder":
                continue
            t2 = copy.deepcopy(t); t2["yaw"][i] = float(t["yaw"][i] + np.pi / 2)
            rot = look(sim, t2, t, level)
            out.append({"id": t["id"], "level": level, "object": o, "index": i, "as_stated": base, "quarter_turned": rot})
        print(t["id"], level, flush=True)
json.dump(out, open(sys.argv[1], "w"))
