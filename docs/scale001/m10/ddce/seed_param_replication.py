"""DDCE CPU check: replicate the Contact-4 peg_insertion per-seed randomization without MuJoCo.

peg_tasks.FactoryPegInsert._factory_randomize draws from np.random.default_rng(seed):
  fixed position U(3), yaw U(1), hand target U(3), hand orientation U(3), held-in-hand noise U(3) = 13 draws.
It runs twice per episode start (robosuite's suite.make resets once, sim_task_server.build_factory resets again),
so the parameters in force are draws 13..25. Both IK passes are assumed to converge on the first attempt
(a retry would consume 6 more draws; detectable afterwards from task.json ik_err).

Trusted analysis only: reads task.json of archived acquisition_practice / methodology_development runs (seeds
2000-2003, 3000-3011). It never computes parameters for any other seed. Output must not enter any agent mount.
Run:  <venv_sim python> -I seed_param_replication.py <contact4 runs dir>  > seed_param_replication.json
"""
import glob, json, sys
import numpy as np

SEEDS = [2000, 2001, 2002, 2003] + list(range(3000, 3012))   # archived practice + development seeds only


def draw(seed):
    rng = np.random.default_rng(seed)
    rng.random(13)                                            # first reset
    u_f = 2 * rng.random(3) - 1; yaw = np.deg2rad(360.0) * rng.random()
    u_h = 2 * rng.random(3) - 1; u_o = 2 * rng.random(3) - 1; u_n = 2 * rng.random(3) - 1
    return dict(f_off=u_f * 0.05, yaw=yaw, h_off=u_h * np.array([.02, .02, .01]), hand_yaw=u_o[2] * 0.785,
                held=u_n * np.array([.003, 0, .003]))


def main(runs):
    out, base, worst, n_runs = {}, None, dict(fixed_pos_m=0.0, yaw_rad=0.0, held_noise_m=0.0, hand_target_m=0.0), 0
    for s in SEEDS:
        fs = sorted(glob.glob(f"{runs}/*/peg_insertion/peg_insertion_s{s}_*/task.json"))
        if not fs:
            continue
        inits = [json.load(open(f))["factory_init"] for f in fs]
        n_runs += len(fs)
        fi, p = inits[0], draw(s)
        fpos = np.array(fi["fixed_pos"])
        b = fpos - np.array([0.6, 0, 0.05]) - p["f_off"]
        base = b if base is None else base
        hand = fpos + np.array([0, 0, 0.025 + 0.047]) + p["h_off"]
        worst["fixed_pos_m"] = max(worst["fixed_pos_m"], float(np.abs(b - base).max()))
        worst["yaw_rad"] = max(worst["yaw_rad"], abs(fi["fixed_yaw"] - p["yaw"]))
        worst["held_noise_m"] = max(worst["held_noise_m"], float(np.abs(np.array(fi["held_noise"]) - p["held"]).max()))
        worst["hand_target_m"] = max(worst["hand_target_m"], float(np.abs(np.array(fi["hand_target"]) - hand).max()))
        out[str(s)] = dict(runs=len(fs), distinct_factory_init=len({json.dumps(i, sort_keys=True) for i in inits}),
                           hole_offset_mm=(p["f_off"] * 1e3).round(1).tolist(),
                           hole_yaw_deg=round(float(np.degrees(p["yaw"])), 1),
                           hand_offset_mm=(p["h_off"] * 1e3).round(1).tolist(),
                           hand_yaw_deg=round(float(np.degrees(p["hand_yaw"])), 1),
                           peg_in_hand_mm=(p["held"] * 1e3).round(2).tolist())
    print(json.dumps(dict(schema="ddce-seed-replication/1", numpy=np.__version__, seeds_checked=len(out),
                          runs_checked=n_runs, robot_base_world=base.tolist(), worst_abs_error=worst,
                          seeds=out), indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
