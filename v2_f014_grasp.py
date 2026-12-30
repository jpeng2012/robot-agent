#!/usr/bin/env python3
"""F014: is the planner's selected grasp a learnable subgoal? Grasp heads (state only; state + scene geometry) predict the
F009 grasp target, which feeds the frozen F010 grasp-conditioned (A) action predictor. PRIVILEGED DIAGNOSTIC.

  <training env python>  v2_f014_grasp.py run <out.json>            heads, cascades, oracle; exports predicted world grasps
  <simulator env python> v2_f014_grasp.py feasibility <out.json>    the frozen generator's checks on the exported grasps
                                                                    (scene built and reset, never stepped)

Target (F009): the planner-selected grasp (grip-site position and orientation, world frame, written by the frozen grasp
generator before the first arm action), expressed in the current end-effector frame: R_eef^T (p_g - p_eef) and the
rotation vector of R_eef^T R_g. Geometry inputs: the F013 scene-geometry block (cup pose in the base frame, planner-
measured drawer opening and cup dimensions). Heads, rows, split and normalization: F011/F013."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_dataset as DS  # noqa: E402
import v2_f005_diagnose as F5  # noqa: E402
import v2_f006_scaling as F6  # noqa: E402
import v2_f008_oracle as F8  # noqa: E402
import v2_f009_intent as F9  # noqa: E402
import v2_f010_probe as F10  # noqa: E402
import v2_f011_subgoal as F11  # noqa: E402
import v2_f013_geometry as F13  # noqa: E402

ROOT = Path(__file__).resolve().parent
GRASPS_OUT = ROOT / "docs/v2_f014/predicted_grasps.json"
VARIANTS = ("S_state", "G_geometry")
SEEDS = F10.SEEDS
REF = {"oracle_grasp": 0.277, "state_only_action_predictor": 0.351, "smolvla_f004": 0.352, "hold_previous": 0.184}
LEARNABLE_MAX, POOR_MIN = 0.305, 0.340


def load():
    train, val = F11.episodes()
    data = {}
    for d in train + val:
        meta, S, n, rows = F10.episode_rows(ROOT / d)
        XA, keep = F10.features(meta, S, n, rows, "A_grasp")
        _, _, P = DS.load_episode(ROOT / d, privileged=True)
        opening, cup, _ = F13.planner_record(d)
        geo = np.concatenate([F8.cup_pose_base(P["priv.obj_pos"][:n], P["priv.obj_quat"][:n], S["obs.base_pose"][:n]), F13.geometry(S, opening, cup, n)], axis=1)
        frows = np.load(F11.FEAT_DIR / f"{F11.episode_key(d)}.npz")["rows"]
        data[d] = {"meta": meta, "S": S, "n": n, "X": XA, "wp": XA[:, 26:32], "keep": keep, "frow": {int(t): i for i, t in enumerate(frows)}, "geo_rows": geo[frows].astype(np.float32),
                   "loc": "A" if S["obs.base_pose"][0, 0] < 2.0 else "B", "_key": d}
    return data, train, val


def to_world(eef_pos, eef_quat, rel):
    Re = F9.quat_mat(eef_quat)
    return eef_pos + Re @ rel[:3], Re @ F9.quat_mat(F11.rv_quat(rel[3:]))


def run(out):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = json.loads(F5.STATS.read_text())["action"]
    std, mean = np.asarray(st["std"], float), np.asarray(st["mean"], float)
    std1 = np.where(std > 0, std, 1.0)
    data, train, val = load()
    sub = json.loads(F6.SUBSETS.read_text())
    src = {e["episode_index"]: e["source"] for e in json.loads((F8.SRC / "meta/v2_source.json").read_text())["episodes"]}
    sets = {"held_out_val": val, "in_sample_27": [src[i] for i in sub["evaluation_episodes"]["in_sample_27"]["episodes"]]}
    adata, atrain, _ = F10.build("A_grasp")
    f10 = json.loads((ROOT / "docs/v2_f010/probe.json").read_text())["variants"]["A_grasp"]["runs"]
    res = {"feature": "V2-F014", "warning": "privileged-information diagnostic", "head": F11.HEAD, "seeds": list(SEEDS), "references": REF, "seeds_detail": []}
    metrics = {k: [] for k in ("oracle",) + VARIANTS}
    gerr = {v: {k: [] for k in sets} for v in VARIANTS}
    exported = {"conventions": "world frame, grip-site position (m) and rotation matrix; predicted at the first arm-control row of each held-out episode", "episodes": {}}
    for d in val:
        gp, gR, prov = F9.selected_grasp(ROOT / d)
        exported["episodes"][d] = {"seed": data[d]["meta"]["seed"], "oracle": {"p": gp.tolist(), "R": gR.tolist(), "candidate_index": prov["candidate_index"]}, "predicted": {}}
    for s in SEEDS:
        a_predict, _ = F10.train("A_grasp", s, adata, atrain, mean.astype(np.float32), std1.astype(np.float32), dev)
        sd = {"seed": s}
        oracle = {k: F11.cascade(data, eps, a_predict, None, std1, mean) for k, eps in sets.items()}
        sd["a_reproduces_f010"] = [oracle["held_out_val"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"], f10[s]["sets"]["held_out_val"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"]]
        metrics["oracle"].append(oracle)
        for v in VARIANTS:
            dv = {d: {**D, "feat": D["geo_rows"]} for d, D in data.items()}
            h, info = F11.train_head(dv, train, v == "G_geometry", s, dev)
            x_of = (lambda D, t: np.concatenate([D["X"][t, :26], D["geo_rows"][D["frow"][t]]])) if v == "G_geometry" else (lambda D, t: D["X"][t, :26])
            metrics[v].append({k: F11.cascade(data, eps, a_predict, lambda D, t: h(x_of(D, t)[None])[0], std1, mean) for k, eps in sets.items()})
            sd[v] = {"best_epoch": info["best_epoch"], "input_dim": info["input_dim"]}
            for k, eps in sets.items():
                R = [(d, t) for d in eps for t in data[d]["frow"] if data[d]["keep"][t]]
                P = h(np.stack([x_of(data[d], t) for d, t in R]))
                Y = np.stack([data[d]["wp"][t] for d, t in R])
                ph = np.array([F5.phase_group(data[d]["meta"]["phases"][data[d]["S"]["label.phase"][t]]) for d, t in R])
                e, ang = np.linalg.norm(P[:, :3] - Y[:, :3], axis=1) * 1e3, F11.rot_angle(P[:, 3:], Y[:, 3:])
                a = ph == "approach"
                # the same error in the world frame: the predicted grasp mapped through the recorded hand pose
                gerr[v][k].append({"approach_translation_mm_median": float(np.median(e[a])), "approach_translation_mm_p90": float(np.percentile(e[a], 90)), "approach_within_10mm_fraction": float((e[a] <= 10).mean()),
                                   "approach_within_20mm_fraction": float((e[a] <= 20).mean()), "approach_rotation_rad_median": float(np.median(ang[a])), "approach_rotation_rad_p90": float(np.percentile(ang[a], 90)),
                                   "all_translation_mm_median": float(np.median(e))})
            for d in val:
                D = data[d]
                t0 = int(np.argmax(D["keep"]))
                pw, Rw = to_world(D["S"]["obs.eef_pos"][t0], D["S"]["obs.eef_quat"][t0], h(x_of(D, t0)[None])[0])
                ap_rows = [t for t in D["frow"] if D["keep"][t] and F5.phase_group(D["meta"]["phases"][D["S"]["label.phase"][t]]) == "approach"]
                W = np.stack([to_world(D["S"]["obs.eef_pos"][t], D["S"]["obs.eef_quat"][t], h(x_of(D, t)[None])[0])[0] for t in ap_rows])
                gp = np.array(exported["episodes"][d]["oracle"]["p"])
                exported["episodes"][d]["predicted"][f"{v}_seed{s}"] = {"p": pw.tolist(), "R": Rw.tolist(), "row": t0, "position_error_mm": float(np.linalg.norm(pw - gp) * 1e3),
                                                                         "rotation_error_rad": float(F11.rot_angle([F8.rotvec(F9.mat_quat(Rw))], [F8.rotvec(F9.mat_quat(np.array(exported['episodes'][d]['oracle']['R'])))])[0]),
                                                                         "world_prediction_spread_over_approach_mm": float(np.linalg.norm(W - W.mean(0), axis=1).mean() * 1e3)}
        res["seeds_detail"].append(sd)
        print(json.dumps(sd), flush=True)
    ap = lambda m: m["by_phase_executed_positions"]["approach"]["arm_error_over_std"]
    agg = lambda xs: {"mean": float(np.mean(xs)), "min": float(np.min(xs)), "max": float(np.max(xs))}
    summ = {}
    for v, R in metrics.items():
        summ[v] = {"held_out_approach": agg([ap(r["held_out_val"]) for r in R]), "in_sample_approach": agg([ap(r["in_sample_27"]) for r in R]), "gap": agg([ap(r["held_out_val"]) - ap(r["in_sample_27"]) for r in R]),
                   "held_out_all_phases": agg([r["held_out_val"]["policy"]["executed_positions_0_9"]["arm_error_over_std"] for r in R]),
                   "held_out_by_phase": {p: agg([r["held_out_val"]["by_phase_executed_positions"][p]["arm_error_over_std"] for r in R]) for p in ("approach", "grasp", "lift", "extraction")},
                   "held_out_displacement_mm_10_steps": agg([r["held_out_val"]["commanded_displacement_error"]["over_10_steps"]["translation_error_mm"]["mean"] for r in R]),
                   "held_out_approach_by_drawer_location": {L: agg([r["held_out_val"]["approach_by_drawer_location"][L]["arm_error_over_std"] for r in R]) for L in R[0]["held_out_val"]["approach_by_drawer_location"]},
                   "held_out_approach_by_subphase": {p: agg([r["held_out_val"]["approach_by_subphase"][p]["arm_error_over_std"] for r in R]) for p in R[0]["held_out_val"]["approach_by_subphase"]}}
        if v in gerr:
            summ[v]["grasp_error"] = {k: {m: agg([x[m] for x in w]) for m in w[0]} for k, w in gerr[v].items()}
            pe = [e["predicted"][f"{v}_seed{s}"] for e in exported["episodes"].values() for s in SEEDS]
            summ[v]["world_grasp_at_first_row"] = {"position_error_mm_median": float(np.median([x["position_error_mm"] for x in pe])), "rotation_error_rad_median": float(np.median([x["rotation_error_rad"] for x in pe])),
                                                   "spread_over_approach_mm_median": float(np.median([x["world_prediction_spread_over_approach_mm"] for x in pe]))}
    summ["G_minus_S_held_out_approach"] = agg([ap(g["held_out_val"]) - ap(s_["held_out_val"]) for g, s_ in zip(metrics["G_geometry"], metrics["S_state"])])
    res["summary"] = summ
    res["decision"] = decide(summ["G_geometry"]["held_out_approach"]["mean"])
    res["decision_state_only"] = decide(summ["S_state"]["held_out_approach"]["mean"])
    for R in metrics.values():
        for r in R:
            for k in r:
                r[k].pop("_chunk", None)
    res["per_seed_metrics"] = metrics
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    GRASPS_OUT.write_text(json.dumps(exported, indent=1))
    print(json.dumps({v: {k: summ[v][k] for k in ("held_out_approach", "in_sample_approach", "gap")} for v in metrics} | {"decision": res["decision"]}, indent=1, default=float))


def decide(g):
    label = "learnable grasp subgoal" if g <= LEARNABLE_MAX else "poor learnability" if g >= POOR_MIN else "intermediate"
    return {"held_out_approach": g, "classification": label, "thresholds": {"learnable_max": LEARNABLE_MAX, "poor_min": POOR_MIN, "oracle_reference": REF["oracle_grasp"]}}


def feasibility(out):
    """The frozen generator's per-frame funnel (fingertip-floor, floating-gripper clearance and retreat, then the arm-level
    grasp_check: IK posture, free pre-grasp retreat, route, closure) on each exported grasp. Each held-out scene is built
    and reset once; the environment is never stepped. The planner's own selected grasp is checked first as a control."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("v1_task_worker", ROOT / "v1_task_worker.py")
    V1W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(V1W)
    W = V1W.X8.W
    F44 = W.J5.F
    G, D = F44.G, F44.D
    ex = json.loads(GRASPS_OUT.read_text())
    res = {"feature": "V2-F014", "method": feasibility.__doc__, "episodes": {}}
    for d, e in ex["episodes"].items():
        g = V1W.Task(e["seed"], "measuring_cup")
        assert int(g.env.timestep) == 0
        cfg = {**F44.CFG, **W.J5.J["grasp_cfg"]}
        g.prep44()
        rc = g.arm_clear(g.d)
        g.pre_thr = min(F44.FREE + cfg["pre_margin_m"], rc[0] - 0.0005)

        def check(p, R):
            p, R = np.array(p), np.array(R)
            a = R[:, 2]
            if (p + a * G.FINGERTIP_BELOW_SITE)[2] - g.floor_z < D.E0D["fingertip_floor_m"]:
                return "float", "fingertip_floor"
            ce, cc = g.float_clear(p, R)
            if ce < F44.NEAR or cc <= 0.0:
                return "float", "gripper_clearance" if ce < F44.NEAR else "cup_penetration"
            if any(g.float_clear(p - a * s, R)[0] < F44.NEAR for s in cfg["float_retreat_m"]):
                return "float", "retreat_clearance"
            stage, rec = g.grasp_check(p, R, cfg)
            return stage, rec.get("reason", "ok") if stage != "ok" else "ok"
        r = {"oracle": check(e["oracle"]["p"], e["oracle"]["R"]), "predicted": {k: {"stage": check(v["p"], v["R"]), "position_error_mm": v["position_error_mm"], "rotation_error_rad": v["rotation_error_rad"]}
                                                                               for k, v in e["predicted"].items()}}
        assert int(g.env.timestep) == 0, "the environment was stepped"
        res["episodes"][d] = r
        g.env.close()
        print(d, r["oracle"], {k: v["stage"] for k, v in r["predicted"].items()}, flush=True)
    tally = {}
    for r in res["episodes"].values():
        for k, v in r["predicted"].items():
            var = k.split("_seed")[0]
            t = tally.setdefault(var, {"checked": 0, "ok": 0, "stages": {}})
            t["checked"] += 1
            t["ok"] += v["stage"][0] == "ok"
            key = f"{v['stage'][0]}:{v['stage'][1]}"
            t["stages"][key] = t["stages"].get(key, 0) + 1
    res["oracle_ok"] = sum(r["oracle"][0] == "ok" for r in res["episodes"].values())
    res["tally"] = tally
    Path(out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"oracle_ok": res["oracle_ok"], "tally": tally}, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] == "run":
        run(a[2])
    elif len(a) > 2 and a[1] == "feasibility":
        feasibility(a[2])
    else:
        sys.exit(__doc__)
