#!/usr/bin/env python3
"""F013: is the planner's current route waypoint learnable from privileged scene geometry, and does route progress
explain the poor generalization? Waypoint heads with different inputs feed the frozen F010 B action predictor.
Training environment's Python. PRIVILEGED-INFORMATION DIAGNOSTIC; no SmolVLA, no simulation.

  python v2_f013_geometry.py run <out.json>

Variants (identical MLP head, rows, split, normalization and cascade; only the inputs differ):
  S  state only                 26-D state (reproduces the F011 state-only cascade)
  A  scene geometry             S + cup pose in the base frame (6, as F008) + drawer-opening and cup geometry (9)
  B  geometry + route progress  A + execution progress (phase one-hot, route-segment position, route length, time in phase)
  C  progress only (control)    S + the same progress features, no scene geometry: checks that progress does not encode
                                the waypoint by itself

Geometry, all measured by the planner before planning and written to grasps/seed_<seed>.json:
  opening: counter-lip, fixture-boundary and front-panel-inner planes (world y) as distances along the robot base x axis;
  counter-lip underside and front-panel top heights (world z); opening depth; cup length, width, height.
Progress: one-hot of the executor's phase label; for free-route rows (transit) the index of the route segment being
followed divided by the route length, 1 for every later phase, 0 for none; the number of route segments / 5; steps since
the phase began / 100. No coordinate of the route, the commanded hand pose or an action enters any input."""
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

ROOT = Path(__file__).resolve().parent
VARIANTS = ("S_state", "A_geometry", "B_geometry_progress", "C_progress_only")
SEEDS = F10.SEEDS
REF = {"oracle": 0.227, "state_only_cascade": 0.366, "frozen_spatial_attention_cascade": 0.345, "smolvla_f004": 0.352, "hold_previous": 0.184}
A_MAX, NONE_MIN = 0.246, 0.317
GEOM_NAMES = ["counter_lip_bx", "fixture_boundary_bx", "front_panel_inner_bx", "counter_lip_underside_z", "front_panel_top_z", "opening_depth", "cup_length", "cup_width", "cup_height"]


def planner_record(d):
    """Selected-grasp record, route length and scene geometry of one episode (all written before the first arm action)."""
    ep = ROOT / d
    col = json.loads((ep / "collection.json").read_text())
    seed = col["v1_result"]["seed"]
    g = json.loads((ep / "grasps" / f"seed_{seed}.json").read_text())
    _, _, prov = F9.selected_grasp(ep)
    cand = g["grasps"][prov["candidate_index"]]
    return g["opening"], g["cup"], len(cand["waypoints"]) + 1


def geometry(S, opening, cup, n):
    """(n, 15): cup pose in the current base frame (F008), then the 9 scene-geometry values."""
    b = S["obs.base_pose"][:n]
    s_yaw = np.sin(b[:, 2])
    planes = [(opening[k] - b[:, 1]) * s_yaw for k in ("counter_lip_y", "fixture_boundary_y", "front_panel_inner_y")]   # world-y planes along the base x axis (base yaw is pi/2 in every scene)
    rest = [np.full(n, opening["counter_lip_underside_z"]), np.full(n, opening["front_panel_top_z"]), np.full(n, opening["opening_depth_m"]),
            np.full(n, cup["length_m"]), np.full(n, cup["width_m"]), np.full(n, cup["height_m"])]
    return np.stack(planes + rest, axis=1)


def progress(meta, S, n, rows, route_len, phase_list):
    """(n, len(phase_list) + 3): phase one-hot, route position, route length, time in phase. Discrete or timing only."""
    lab = [meta["phases"][i] for i in S["label.phase"][:n]]
    out = np.zeros((n, len(phase_list) + 3))
    start = 0
    for t in range(n):
        if t > 0 and lab[t] != lab[t - 1]:
            start = t
        if lab[t] in phase_list:
            out[t, phase_list.index(lab[t])] = 1.0
        if rows[t] is not None:
            out[t, -3] = (rows[t]["segment"] + 1) / route_len if lab[t] == "transit" else 1.0
        out[t, -2] = route_len / 5.0
        out[t, -1] = (t - start) / 100.0
    return out


def route_segment_rows(d):
    """F010 rows plus the index of the route segment containing the commanded point (transit rows), recomputed the same way."""
    meta, S, n, rows = F10.episode_rows(ROOT / d)
    tr = json.loads((ROOT / d / "v1_trace.json").read_text())
    xt, R0 = tr["extraction_trace"], len((tr.get("retreat_trace") or {}).get("trace") or [])
    gp, gR, prov = F9.selected_grasp(ROOT / d)
    col = json.loads((ROOT / d / "collection.json").read_text())
    cand = json.loads((ROOT / d / "grasps" / f"seed_{col['v1_result']['seed']}.json").read_text())["grasps"][prov["candidate_index"]]
    pts = [S["obs.eef_pos"][R0]] + [np.array(p, float) for p, _ in cand["waypoints"]] + [np.array(cand["pre"], float)]
    for t in range(R0, n):
        seg = 0
        if xt[t - R0]["phase"] == "transit":
            c = np.array(xt[t - R0]["cmd_pos"], float)
            dist = [float(np.linalg.norm(c - a - np.clip((c - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1) * (b - a))) for a, b in zip(pts[:-1], pts[1:])]
            seg = int(np.argmin(dist))
        rows[t]["segment"] = seg
    return meta, S, n, rows


def build():
    """F011 data (rows, true waypoint, B input) plus the extra inputs of every variant on the F011 feature rows."""
    data, train, val = F11.load_all()
    phase_list = sorted({data[d]["meta"]["phases"][i] for d in train for i in data[d]["S"]["label.phase"][:data[d]["n"]]})
    seg_stats = {}
    for d in train + val:
        meta, S, n, rows = route_segment_rows(d)
        _, _, P = DS.load_episode(ROOT / d, privileged=True)
        opening, cup, route_len = planner_record(d)
        cup_pose = F8.cup_pose_base(P["priv.obj_pos"][:n], P["priv.obj_quat"][:n], S["obs.base_pose"][:n])
        geo = np.concatenate([cup_pose, geometry(S, opening, cup, n)], axis=1)
        prog = progress(meta, S, n, rows, route_len, phase_list)
        D = data[d]
        idx = sorted(D["frow"], key=D["frow"].get)
        D["extra"] = {"S_state": np.zeros((len(idx), 0)), "A_geometry": geo[idx], "B_geometry_progress": np.concatenate([geo, prog], axis=1)[idx], "C_progress_only": prog[idx]}
        if d in train:
            for t in range(n):
                if rows[t] is not None and meta["phases"][S["label.phase"][t]] == "transit":
                    seg_stats.setdefault((rows[t]["segment"], route_len), []).append(D["wp"][t, :3])
    spread = {f"segment {k[0]} of {k[1]}": {"rows": len(v), "waypoint_translation_std_m": np.std(np.array(v), axis=0).round(4).tolist()} for k, v in sorted(seg_stats.items()) if len(v) > 50}
    return data, train, val, phase_list, spread


def run(out):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = json.loads(F5.STATS.read_text())["action"]
    std, mean = np.asarray(st["std"], float), np.asarray(st["mean"], float)
    std1 = np.where(std > 0, std, 1.0)
    data, train, val, phase_list, spread = build()
    sub = json.loads(F6.SUBSETS.read_text())
    src = {e["episode_index"]: e["source"] for e in json.loads((F8.SRC / "meta/v2_source.json").read_text())["episodes"]}
    sets = {"held_out_val": val, "in_sample_27": [src[i] for i in sub["evaluation_episodes"]["in_sample_27"]["episodes"]]}
    bdata, btrain, _ = F10.build("B_waypoint")
    f10 = json.loads((ROOT / "docs/v2_f010/probe.json").read_text())["variants"]["B_waypoint"]["runs"]
    res = {"feature": "V2-F013", "warning": "privileged-information diagnostic", "head": F11.HEAD, "rows": "every 4th row (F011 feature rows)", "seeds": list(SEEDS), "references": REF,
           "inputs": {"geometry_names": ["cup_x_base", "cup_y_base", "cup_z", "cup_rx_base", "cup_ry_base", "cup_rz_base"] + GEOM_NAMES, "phase_one_hot": phase_list, "progress_extra": ["route_position", "route_segments_over_5", "steps_in_phase_over_100"]},
           "progress_leakage_check": {"waypoint_translation_spread_within_a_route_segment": spread}, "seeds_detail": []}
    metrics = {v: [] for v in VARIANTS}
    wp = {v: {k: [] for k in sets} for v in VARIANTS}
    for s in SEEDS:
        b_predict, _ = F10.train("B_waypoint", s, bdata, btrain, mean.astype(np.float32), std1.astype(np.float32), dev)
        sd = {"seed": s}
        o = F11.cascade(data, val, b_predict, None, std1, mean)
        sd["b_reproduces_f010"] = [o["by_phase_executed_positions"]["approach"]["arm_error_over_std"], f10[s]["sets"]["held_out_val"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"]]
        for v in VARIANTS:
            dv = {d: {**D, "feat": D["extra"][v].astype(np.float32)} for d, D in data.items()}
            h_pred, h_info = F11.train_head(dv, train, v != "S_state", s, dev)
            fn = (lambda D, t, dd=dv: h_pred(np.concatenate([D["X"][t, :26], dd[D["_key"]]["feat"][D["frow"][t]]])[None])[0]) if v != "S_state" else (lambda D, t: h_pred(D["X"][t, :26][None])[0])
            keyed = {d: {**D, "_key": d} for d, D in data.items()}
            metrics[v].append({k: F11.cascade(keyed, eps, b_predict, fn, std1, mean) for k, eps in sets.items()})
            sd[v] = {"best_epoch": h_info["best_epoch"], "input_dim": h_info["input_dim"], "train_rows": h_info["train_rows"]}
            for k, eps in sets.items():
                X, Y, ph = [], [], []
                for d in eps:
                    D = dv[d]
                    for t, i in D["frow"].items():
                        if D["keep"][t]:
                            X.append(np.concatenate([D["X"][t, :26], D["feat"][i]]) if v != "S_state" else D["X"][t, :26])
                            Y.append(D["wp"][t])
                            ph.append(F5.phase_group(D["meta"]["phases"][D["S"]["label.phase"][t]]))
                P, Y, ph = h_pred(np.array(X)), np.array(Y), np.array(ph)
                e, a = np.linalg.norm(P[:, :3] - Y[:, :3], axis=1) * 1e3, ph == "approach"
                wp[v][k].append({"approach_translation_mm_median": float(np.median(e[a])), "approach_translation_mm_p90": float(np.percentile(e[a], 90)), "approach_within_20mm_fraction": float((e[a] <= 20).mean()),
                                 "approach_rotation_rad_median": float(np.median(F11.rot_angle(P[a, 3:], Y[a, 3:])))})
        res["seeds_detail"].append(sd)
        print(json.dumps(sd), flush=True)
    ap = lambda m: m["by_phase_executed_positions"]["approach"]["arm_error_over_std"]
    agg = lambda xs: {"mean": float(np.mean(xs)), "min": float(np.min(xs)), "max": float(np.max(xs))}
    summ = {}
    for v in VARIANTS:
        R = metrics[v]
        summ[v] = {"held_out_approach": agg([ap(r["held_out_val"]) for r in R]), "in_sample_approach": agg([ap(r["in_sample_27"]) for r in R]), "gap": agg([ap(r["held_out_val"]) - ap(r["in_sample_27"]) for r in R]),
                   "held_out_all_phases": agg([r["held_out_val"]["policy"]["executed_positions_0_9"]["arm_error_over_std"] for r in R]),
                   "held_out_by_phase": {p: agg([r["held_out_val"]["by_phase_executed_positions"][p]["arm_error_over_std"] for r in R]) for p in ("approach", "grasp", "lift", "extraction")},
                   "held_out_approach_by_drawer_location": {L: agg([r["held_out_val"]["approach_by_drawer_location"][L]["arm_error_over_std"] for r in R]) for L in R[0]["held_out_val"]["approach_by_drawer_location"]},
                   "held_out_approach_by_subphase": {p: agg([r["held_out_val"]["approach_by_subphase"][p]["arm_error_over_std"] for r in R]) for p in R[0]["held_out_val"]["approach_by_subphase"]},
                   "waypoint_error": {k: {m: agg([x[m] for x in w]) for m in w[0]} for k, w in wp[v].items()}}
    summ["B_minus_A_held_out_approach"] = agg([ap(b["held_out_val"]) - ap(a["held_out_val"]) for a, b in zip(metrics["A_geometry"], metrics["B_geometry_progress"])])
    summ["A_minus_S_held_out_approach"] = agg([ap(a["held_out_val"]) - ap(b["held_out_val"]) for a, b in zip(metrics["A_geometry"], metrics["S_state"])])
    res["summary"] = summ
    res["decision"] = decide(summ["A_geometry"]["held_out_approach"]["mean"], summ["B_geometry_progress"]["held_out_approach"]["mean"])
    for R in metrics.values():
        for r in R:
            for k in r:
                r[k].pop("_chunk", None)
    res["per_seed_metrics"] = metrics
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({v: {k: summ[v][k] for k in ("held_out_approach", "in_sample_approach", "gap")} for v in VARIANTS} | {"decision": res["decision"]}, indent=1, default=float))


def decide(a, b):
    """The predeclared F013 interpretation on held-out approach error (mean of seeds)."""
    if a <= A_MAX:
        label = "scene geometry sufficient for this probe"
    elif b <= A_MAX:
        label = "A fails, B succeeds: route-progress ambiguity is a major contributor"
    elif a >= NONE_MIN and b >= NONE_MIN:
        label = "both fail: investigate the waypoint target definition, route selection and dataset limits"
    else:
        label = "intermediate"
    return {"A_geometry_held_out_approach": a, "B_geometry_progress_held_out_approach": b, "classification": label, "thresholds": {"sufficient_max": A_MAX, "fail_min": NONE_MIN}}


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        sys.exit(__doc__)
