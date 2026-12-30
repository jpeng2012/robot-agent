# OS2 CPU dry run of the composed adapter (no simulator): recorded robot commands of the K1 development recordings at step
# 600, the robot imagined to follow the adapter's commands, every chunk through the runtime's own validate_chunk.
# It shows that the adapter returns accepted motions within the call limits. It says nothing about the door or the cameras.
#   policy-venv python -B os2_dryrun.py <composed program> <out.json>
import glob, json, sys, numpy as np
sys.path.insert(0, ".")
import scale001_m3_runtime as RT
from scale001_m3_kin import Kinematics
O = "../external/scale001/out"; URDF = str(RT.URDF); T = 600
g = {"__name__": "__candidate__", "__builtins__": __builtins__}
exec(compile(open(sys.argv[1]).read(), "candidate.py", "exec"), g)
rows = []
for ep in sorted(glob.glob(f"{O}/m4r1/k1A_score*_v*/record/ep*_seed*")):
    st = [json.loads(l) for l in open(f"{ep}/steps.jsonl")]
    if len(st) <= T: continue                                       # the episode ended before the verification point
    sit = json.load(open(f"{ep}/summary.json"))["plan"]["situation"]
    h = np.load(f"{O}/m10k1/agent_A/{sit}/history.npz", allow_pickle=True)
    cmd = np.array([r["state"] for r in st[1:T + 1]], float)                # the commanded state after steps 1..T, as the history trace
    hist = {"robot": {"urdf": URDF, "base_pose": h["robot/base_pose"], "bounds_lo": h["robot/bounds_lo"], "bounds_hi": h["robot/bounds_hi"]}, "trace": {"joint_cmd": cmd}}
    kin = Kinematics(URDF, h["robot/base_pose"])
    row = {"episode": ep.split("record/")[0][-14:-1] + " " + ep[-5:], "early_call": None, "decisions": [], "steps": 0, "rejected": None}
    cap = g["RecoveryCapability"](); cap.reset("open the microwave", hist)
    row["early_call"] = cap.step({"step": np.array(500), "joint_cmd": cmd[499]}, 300)["status"]
    cap.reset("open the microwave", hist)
    jc, zmin = cmd[-1].copy(), 9.0
    for _ in range(20):
        left = RT.BOUNDS["invocation_steps"] - row["steps"]
        d = cap.step({"step": np.array(T + row["steps"]), "joint_cmd": jc}, left)
        row["decisions"].append({"at": T + row["steps"], "status": d["status"], "n": None if d["actions"] is None else len(d["actions"]), "evidence": d["evidence"][-70:]})
        if d["status"] != "continue": break
        bad = RT.validate_chunk(d["actions"], jc, kin, left)
        if bad: row["rejected"] = bad; break
        for a in d["actions"]:
            zmin = min(zmin, *(kin.fk(s, a[sl])["tcp"][2, 3] for s, sl in (("left", slice(0, 6)), ("right", slice(7, 13)))))
        jc = np.asarray(d["actions"][-1], float); row["steps"] += len(d["actions"])
    row.update(end=row["decisions"][-1]["status"], evidence=row["decisions"][-1]["evidence"], min_tcp_z=round(float(zmin), 3),
               home_error=round(float(np.max(np.abs(np.delete(jc - cmd[0], [6, 13])))), 4), grippers=[round(float(jc[6]), 2), round(float(jc[13]), 2)])
    rows.append(row)
n = len(rows); done = [r for r in rows if r["evidence"].endswith("at view pose")]
out = {"episodes_at_step_600": n, "declined_before_600": sum(r["early_call"] == "abstain" for r in rows), "rejected_by_validator": sum(r["rejected"] is not None for r in rows),
       "reached_view_pose": len(done), "arm_kept_in_place": sum("stay=none" not in r["evidence"] for r in done), "release_needed": sum("release=none" not in r["evidence"] for r in rows),
       "steps_min_max": [min(r["steps"] for r in rows), max(r["steps"] for r in rows)], "min_tcp_z": min(r["min_tcp_z"] for r in rows),
       "max_home_error": max(r["home_error"] for r in done) if done else None, "rows": rows}
json.dump(out, open(sys.argv[2], "w"), indent=1)
print({k: v for k, v in out.items() if k != "rows"}, file=sys.stderr)
