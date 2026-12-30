#!/usr/bin/env python3
"""ARL000 extension: feasibility of an object-centric world model for model-based agent RL. FEASIBILITY ONLY: nothing
here trains an agent, changes a controller, policy or evaluator, or is a candidate for adoption.

  python arl000_wm_study.py audit      docs/agent_rl/arl000_world_model/data_audit.json: the high-level skill
                                       transitions V2 recorded (traces/v2/f045 .. f068) and ARL000's own rows
  python arl000_wm_study.py dataset    traces/agent_rl/arl000/wm/transitions.json: one row per executed move with
                                       every object's state before and after (ARL000's closed-loop rows)
  python arl000_wm_study.py smoke      the one-step dynamics smoke test against the simple baselines (needs torch)
  python arl000_wm_study.py summary    docs/agent_rl/arl000_world_model/summary.json

A "transition" here is one high-level decision with its outcome (a pick-and-place skill execution, a look, a refusal),
not a simulator frame."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT, TR, V2 = ROOT / "docs" / "agent_rl" / "arl000_world_model", ROOT / "traces" / "agent_rl" / "arl000", ROOT / "traces" / "v2"
FEATURES = [f"f0{k}" for k in range(45, 69)]
STOP_CONTACT = ("contact with another object", "another object displaced", "robot contact with the kitchen")


def _lines(f):
    with open(f, errors="ignore") as h:
        for x in h:
            x = x.strip()
            if x.startswith("{"):
                try:
                    yield json.loads(x)
                except Exception:
                    continue


def _move_stats(c, mv):
    c["moves"] += 1
    c["moves_complete"] += bool(mv.get("complete"))
    stop = mv.get("stop")
    if stop:
        c["moves_monitor_stop"] += 1
        c["stop:" + stop.split(" (")[0]] += 1
        c["moves_contact_stop"] += stop.startswith(STOP_CONTACT)
    elif not mv.get("complete"):
        c["moves_failed_without_stop"] += 1
        a, b = mv.get("skill_a") or {}, mv.get("skill_b") or {}
        c["fail:" + ("no stable grasp" if a and not a.get("stable_grasp") else str(b.get("reason") or "unknown"))] += 1
    for k, name in (("achieved_minus_intended", "has_achieved_minus_intended"), ("f064", "has_true_pose_before_and_after_of_the_moved_object"), ("measured", "has_true_scene_feasibility_and_clearance"),
                    ("held", "has_in_hand_error"), ("decided_on", "has_deciding_look"), ("state_before", "has_every_object_state_before_and_after")):
        c[name] += k in mv
    c["has_steps"] += "steps" in mv
    c["wrong_object"] += bool(mv.get("wrong_object"))


def _episode(c, e, objs):
    if not isinstance(e, dict) or "moves" not in e:
        return
    c["episodes"] += 1
    if not e.get("valid", True):
        c["episodes_invalid"] += 1
        return
    c["episodes_complete"] += bool(e.get("complete"))
    c["episodes_with_two_or_more_moves"] += len(e["moves"]) >= 2
    c["end:" + str(e.get("end"))] += 1
    for mv in e["moves"]:
        _move_stats(c, mv)
        if mv.get("name"):
            objs.add(mv["name"])
    c["plans"] += len(e.get("plans") or [])
    rp = e.get("replans")
    c["replans"] += (len(rp) if isinstance(rp, list) else int(rp or 0)) if rp else sum(isinstance(p, dict) and ("replan" in p or "replan_after" in p) for p in (e.get("plans") or []))
    c["refusals"] += len(e.get("refusals") or []) + (e.get("end") == "next move not feasible in the observed scene" and not e.get("refusals"))
    c["overview_looks"] += len(e.get("views") or [])
    ev = e.get("event")
    if isinstance(ev, dict):
        c["displacement_events"] += 1
        c["event:" + str(ev.get("kind"))] += 1
        c["events_task_object_displaced"] += bool(ev.get("task_object_displaced"))
        c["events_identity_unobservable"] += bool(ev.get("look_alikes_both_displaced"))
    L = e.get("looks") or {}
    for looks in (L.values() if isinstance(L, dict) else [L]):
        looks = [lk for lk in looks if isinstance(lk, dict)]
        c["looks"] += len(looks)
        for lk in looks:
            c["looks_abstaining"] += bool(lk.get("abstain"))
            c["looks_with_true_error_record"] += "error" in lk or "f064" in lk
            for o in lk.get("objects") or []:
                st = o.get("status")
                if st in ("lost", "occluded", "ambiguous", "reacquired", "held", "missing"):
                    c["look_object:" + st] += 1


def audit():
    per, objs, tasks, kinds = {}, set(), set(), Counter()
    for feat in FEATURES + ["arl000"]:
        root = (V2 / feat) if feat != "arl000" else TR / "compose"
        c = Counter()
        for f in sorted(root.rglob("*.jsonl")) if root.exists() else []:
            if "pilot" in f.parts or "unadopted" in f.parts:
                continue
            for r in _lines(f):
                if "conditions" in r and isinstance(r["conditions"], dict):
                    c["task_rows"] += 1
                    tasks.add(r.get("id"))
                    kinds[str(r.get("kind"))] += 1
                    for e in r["conditions"].values():
                        _episode(c, e, objs)
                elif "episode" in r and isinstance(r["episode"], dict):                 # F060 / F068 diagnostic rows
                    _episode(c, r["episode"], objs)
                    c["diagnostic_points_with_every_object_truth_before_and_after"] += sum(p.get("kind") == "move" and "truth_after" in p for p in r.get("points") or [])
                else:
                    for key in ("learned", "expert"):                                   # single-object grasp-then-place rows (F046, F066, F067)
                        e = r.get(key)
                        if isinstance(e, dict) and "skill_a" in e:
                            c["single_object_skill_episodes"] += 1
                            c["single_object_complete"] += bool(e.get("complete"))
                            if e.get("stop"):
                                c["single_object_monitor_stop"] += 1
                                c["single_stop:" + e["stop"].split(" (")[0]] += 1
                            elif not e.get("complete"):
                                c["single_object_failed_without_stop"] += 1
                            objs.add(r.get("object") or r.get("name") or "?")
                    if "shadow" in r:
                        c["perception_only_rows"] += 1
        per[feat] = dict(c)
    tot = Counter()
    for c in per.values():
        tot.update({k: v for k, v in c.items() if not k.startswith(("end:", "stop:", "fail:", "event:", "look_object:", "single_stop:"))})
    grouped = {p: dict(sum((Counter({k[len(p):]: v for k, v in c.items() if k.startswith(p)}) for c in per.values()), Counter())) for p in ("stop:", "fail:", "event:", "look_object:", "single_stop:", "end:")}
    frames = 109000
    a = {"feature": "ARL000 world-model extension", "what": "counts of recorded high-level transitions; nothing was rerun for this audit", "sources": "traces/v2/f045 .. f068 (*.jsonl, pilots and unadopted runs excluded) and traces/agent_rl/arl000/compose",
         "labelled_frames_for_comparison": frames, "totals": dict(tot), "breakdowns": grouped, "per_feature": per, "distinct": {"task_ids": len(tasks - {None}), "moved_objects": sorted(o for o in objs if o), "task_kinds": dict(kinds)},
         "recorded_per_move": {"always": ["object moved", "grasp candidate", "skill A steps, stop, stable grasp", "skill B verdict and steps", "complete", "monitor stop reason", "total steps"],
                               "from F057 on": ["the deciding look (status, support)", "in-hand error", "harness aim error", "achieved minus intended (x, y, yaw) of the moved object"],
                               "from F061 on": ["planner's check and clearance on the true scene, measured robot and object clearances"], "from F064 on": ["true pose of the moved object before and after"],
                               "only in F060, F068 diagnostics and ARL000": ["every object's true state before and after the move"],
                               "not recorded anywhere": ["robot joint state at the decision", "per-step contact forces", "other objects' displacement during a completed move (except through the monitor's stop)"]},
         "recorded_per_look": ["per-object status (accepted, held, lost, occluded, ambiguous, reacquired, missing)", "estimate and its support", "true-pose error (harness record)", "cluster geometry", "abstention and its reason"],
         "notes": ["an episode with a harness event has one unannounced displacement of one or two objects", "scripted and learned-policy episodes are both counted; most multi-object rows from F055 on are learned-policy episodes on estimated state",
                   "the same task and reset recur across conditions and features: rows are not independent draws of layouts"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_audit.json").write_text(json.dumps(a, indent=1) + "\n")
    print(json.dumps({"totals": a["totals"], "breakdowns": {k: v for k, v in grouped.items() if k != "end:"}, "distinct": {"task_ids": a["distinct"]["task_ids"], "objects": a["distinct"]["moved_objects"]}}, indent=1))
    print({f: (c.get("episodes", 0), c.get("moves", 0), c.get("single_object_skill_episodes", 0)) for f, c in per.items()})


# ---------------------------------------------------------------------------------------------- one-step dynamics data
SMOKE_FEATURES = ["f061", "f062", "f063", "f064", "f065", "f066", "f067"]
OBJ = ["cookie_dough", "ice_cube_s", "ice_cube_m", "ice_cube_m_b", "ice_cube_l", "sugar_cube"]


def _heldout(task_id):
    import hashlib
    return int(hashlib.sha256(str(task_id).encode()).hexdigest(), 16) % 5 == 0          # one task in five, by id: every row of a task is on one side


def dataset():
    """One row per recorded pick-and-place of F061-F067 that has the planner's pre-move check on the true scene.
    Inputs are known before the move; targets are what the move did. `aim_error_m` is a harness measurement (the
    estimate's error at the grasp) and is kept apart: the agent does not have it."""
    import re
    rows = []
    for feat in SMOKE_FEATURES:
        for f in sorted((V2 / feat).rglob("*.jsonl")):
            if "pilot" in f.parts or "unadopted" in f.parts:
                continue
            scripted = "scripted" in f.name or "expert" in f.name
            for r in _lines(f):
                if not isinstance(r.get("conditions"), dict):
                    continue
                for cd, e in r["conditions"].items():
                    if not isinstance(e, dict) or not e.get("valid", True):
                        continue
                    for k, m in enumerate(e.get("moves") or []):
                        ts = (m.get("measured") or {}).get("true_scene")
                        if not ts or ts.get("clearance_m") is None or m.get("name") not in OBJ:
                            continue
                        c = re.match(r"a(\d+)_f(\d)_o([+-]\d+)_h([+-]\d+)_t([+-]\d+)", m.get("candidate") or "")
                        res = m.get("achieved_minus_intended")
                        stop = m.get("stop")
                        rows.append({"task": r.get("id"), "feature": feat, "level": cd.split("@")[-1], "condition": cd.split("@")[0], "scripted": bool(scripted), "index": k, "object": m["name"], "buffer": bool(m.get("buffer")),
                                     "cand_angle_deg": float(c.group(1)) if c else 0.0, "cand_h": float(c.group(4)) if c else 0.0, "clearance_m": float(ts["clearance_m"]), "joint_rad": float(ts.get("joint_rad") or 0.0),
                                     "planner_accepts_on_truth": bool(ts.get("planner_accepts_the_move")), "nearest_part": (ts.get("nearest") or [None, None])[1], "aim_error_m": m.get("harness_aim_error_m"),
                                     "complete": bool(m.get("complete")), "stop": stop.split(" (")[0] if stop else None, "contact_stop": bool(stop and stop.startswith(STOP_CONTACT)),
                                     "residual": [float(v) for v in res] if res and m.get("grasped", True) and (m.get("skill_b") or {}).get("final_xy_err_m") is not None else None, "steps": int(m.get("steps") or 0),
                                     "heldout": _heldout(r.get("id"))})
    out = TR / "wm"
    out.mkdir(parents=True, exist_ok=True)
    (out / "v2_moves.json").write_text(json.dumps(rows) + "\n")
    tr, te = [x for x in rows if not x["heldout"]], [x for x in rows if x["heldout"]]
    info = {"rows": len(rows), "train": len(tr), "heldout": len(te), "tasks": len({x["task"] for x in rows}), "heldout_tasks": len({x["task"] for x in te}), "complete": sum(x["complete"] for x in rows),
            "not_complete": sum(not x["complete"] for x in rows), "monitor_stops": sum(x["stop"] is not None for x in rows), "contact_stops": sum(x["contact_stop"] for x in rows), "with_residual": sum(x["residual"] is not None for x in rows),
            "scripted_rows": sum(x["scripted"] for x in rows), "by_level": dict(Counter(x["level"] for x in rows)), "by_object": dict(Counter(x["object"] for x in rows)),
            "planner_rejects_on_truth": sum(not x["planner_accepts_on_truth"] for x in rows), "clearance_below_5mm": sum(x["clearance_m"] < 0.005 for x in rows), "clearance_below_0": sum(x["clearance_m"] < 0 for x in rows)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "smoke_dataset.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


# -------------------------------------------------------------------------------------------------------- smoke test
def _features(x, oracle=False):
    import math
    a = math.radians(x["cand_angle_deg"])
    f = [float(x["object"] == o) for o in OBJ] + [float(x["level"] == "nominal"), float(x["buffer"]), math.sin(a), math.cos(a), x["cand_h"] / 50.0, max(-0.02, min(0.05, x["clearance_m"])) * 50.0, x["joint_rad"],
                                                  float(x["planner_accepts_on_truth"]), float(x["nearest_part"] == "hand"), min(x["index"], 4) / 4.0, float(x["scripted"])]
    return f + ([min(0.03, x["aim_error_m"] or 0.0) * 100.0] if oracle else [])


def _auc(p, y):
    import numpy as np
    p, y = np.asarray(p, float), np.asarray(y, bool)
    if y.all() or not y.any():
        return None
    r = np.argsort(np.argsort(p)) + 1.0
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def _cls(p, y):
    import numpy as np
    p, y = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4), np.asarray(y, float)
    return {"brier": float(np.mean((p - y) ** 2)), "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), "auc": _auc(p, y)}


def smoke():
    """Does a small learned one-step model predict what a recorded move did better than the simple baselines?
    Target 1: the move does NOT complete (probability). Target 2: where the object actually ends relative to the
    commanded target (x, y in metres, yaw), as a Gaussian. Held-out tasks only; three training seeds."""
    import time

    import numpy as np
    import torch
    torch.set_num_threads(4)
    rows = json.loads((TR / "wm" / "v2_moves.json").read_text())
    tr, te = [x for x in rows if not x["heldout"]], [x for x in rows if x["heldout"]]
    yf = lambda R: np.array([not x["complete"] for x in R], float)       # noqa: E731
    out = {"rows": {"train": len(tr), "heldout": len(te)}, "failure": {}, "residual": {}, "contact_stop": {}}
    # ---- failure probability: baselines
    key = lambda x: (x["object"], x["level"])                            # noqa: E731
    rate = lambda R: (sum(not x["complete"] for x in R) + 1) / (len(R) + 2)     # noqa: E731
    by = defaultdict(list)
    for x in tr:
        by[key(x)].append(x)
    geo = {k: rate([x for x in tr if x["planner_accepts_on_truth"] == k]) for k in (True, False)}
    bins = [-1.0, 0.0, 0.005, 0.01, 0.02, 1.0]
    cb = lambda x: next(i for i in range(len(bins) - 1) if bins[i] <= x["clearance_m"] < bins[i + 1]) if -1.0 <= x["clearance_m"] < 1.0 else 0     # noqa: E731
    clr = {i: rate([x for x in tr if cb(x) == i]) for i in range(len(bins) - 1)}
    y = yf(te)
    out["failure"]["baselines"] = {"commanded target (every move completes)": _cls(np.zeros(len(te)), y), "empirical, one rate": _cls(np.full(len(te), rate(tr)), y),
                                   "empirical, per object and noise level": _cls([rate(by[key(x)]) if by[key(x)] else rate(tr) for x in te], y),
                                   "geometric, the planner's verdict on the true scene": _cls([geo[x["planner_accepts_on_truth"]] for x in te], y),
                                   "geometric, clearance bins": _cls([clr[cb(x)] for x in te], y)}
    out["failure"]["heldout_failure_rate"] = float(y.mean())
    # ---- residual: baselines
    R_tr, R_te = [x for x in tr if x["residual"]], [x for x in te if x["residual"]]
    res = lambda R: np.array([x["residual"] for x in R], float)           # noqa: E731
    yr = res(R_te)
    g = defaultdict(list)
    for x in R_tr:
        g[key(x)].append(x["residual"])
    mu = {k: np.mean(v, 0) for k, v in g.items()}
    sd = {k: np.std(v, 0) + 1e-6 for k, v in g.items()}
    gm, gs = res(R_tr).mean(0), res(R_tr).std(0) + 1e-6

    def reg(pm, ps):
        pm, ps = np.asarray(pm), np.asarray(ps)
        nll = 0.5 * np.log(2 * np.pi * ps ** 2) + (yr - pm) ** 2 / (2 * ps ** 2)
        return {"xy_error_mm_mean": float(np.mean(np.hypot(*(yr - pm)[:, :2].T)) * 1000), "xy_error_mm_median": float(np.median(np.hypot(*(yr - pm)[:, :2].T)) * 1000), "yaw_error_deg_mean": float(np.degrees(np.mean(np.abs(yr[:, 2] - pm[:, 2])))),
                "gaussian_nll_per_dim": float(nll.mean())}
    out["residual"]["baselines"] = {"commanded target (no residual), empirical spread": reg(np.zeros_like(yr), np.tile(np.sqrt((res(R_tr) ** 2).mean(0)), (len(yr), 1))),
                                    "empirical mean and spread, pooled": reg(np.tile(gm, (len(yr), 1)), np.tile(gs, (len(yr), 1))),
                                    "empirical mean and spread, per object and noise level": reg([mu.get(key(x), gm) for x in R_te], [sd.get(key(x), gs) for x in R_te])}
    out["residual"]["no_change_prediction"] = "error is the whole carry: at least 80 mm by the skill's minimum transport distance"
    # ---- learned: a small MLP, three seeds
    learned = {}
    for oracle in (False, True):
        Xtr, Xte = torch.tensor([_features(x, oracle) for x in tr], dtype=torch.float32), torch.tensor([_features(x, oracle) for x in te], dtype=torch.float32)
        Ytr = torch.tensor(yf(tr), dtype=torch.float32)
        Mtr = torch.tensor([x["residual"] is not None for x in tr])
        Rtr = torch.tensor([x["residual"] or [0, 0, 0] for x in tr], dtype=torch.float32) * 100.0          # centimetres and centiradians
        Mte = np.array([x["residual"] is not None for x in te])
        runs, t_train = [], []
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Linear(64, 7))
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
            t0 = time.time()
            for epoch in range(40):
                perm = torch.randperm(len(Xtr))
                for k in range(0, len(Xtr), 256):
                    i = perm[k:k + 256]
                    o = net(Xtr[i])
                    l1 = torch.nn.functional.binary_cross_entropy_with_logits(o[:, 0], Ytr[i])
                    m, ls = o[:, 1:4], o[:, 4:7].clamp(-4, 3)
                    nll = (ls + (Rtr[i] - m) ** 2 / (2 * torch.exp(2 * ls)))[Mtr[i]].mean()
                    opt.zero_grad()
                    (l1 + nll).backward()
                    opt.step()
            t_train.append(time.time() - t0)
            with torch.no_grad():
                o = net(Xte).numpy()
            p = 1 / (1 + np.exp(-o[:, 0]))
            runs.append({"failure": _cls(p, y), "residual": reg(o[Mte, 1:4] / 100.0, np.exp(np.clip(o[Mte, 4:7], -4, 3)) / 100.0),
                         "failure_on_tight_clearance_below_5mm": _cls(p[[x["clearance_m"] < 0.005 for x in te]], y[[x["clearance_m"] < 0.005 for x in te]]),
                         "predicted_spread_xy_mm_range": [float(np.percentile(np.exp(o[Mte, 4]) * 10, 5)), float(np.percentile(np.exp(o[Mte, 4]) * 10, 95))]})
            if seed == 0 and not oracle:
                (TR / "wm" / "mlp_seed0.json").write_text(json.dumps({"layers": [[w.tolist() for w in (net[k].weight, net[k].bias)] for k in (0, 2, 4)], "features": "arl000_wm_study._features", "units": "cm, crad"}))
                net_b = net
        agg = lambda path: [float(np.mean([_get(r, path) for r in runs])), float(np.min([_get(r, path) for r in runs])), float(np.max([_get(r, path) for r in runs]))]     # noqa: E731
        learned["with the harness aim error (not available to the agent)" if oracle else "agent-available inputs"] = {
            "parameters": int(sum(p.numel() for p in net.parameters())), "train_s_per_run_cpu": float(np.mean(t_train)), "seeds": 3,
            "failure_brier_mean_min_max": agg(("failure", "brier")), "failure_log_loss_mean_min_max": agg(("failure", "log_loss")), "failure_auc_mean_min_max": agg(("failure", "auc")),
            "failure_auc_tight_clearance_mean_min_max": agg(("failure_on_tight_clearance_below_5mm", "auc")),
            "residual_xy_error_mm_mean_min_max": agg(("residual", "xy_error_mm_mean")), "residual_nll_mean_min_max": agg(("residual", "gaussian_nll_per_dim")), "residual_yaw_error_deg_mean_min_max": agg(("residual", "yaw_error_deg_mean")),
            "runs": runs}
    out["learned"] = learned
    out["failure"]["baselines_on_tight_clearance_below_5mm"] = {"empirical, one rate": _cls(np.full(int(sum(x["clearance_m"] < 0.005 for x in te)), rate(tr)), y[[x["clearance_m"] < 0.005 for x in te]]),
                                                                "geometric, clearance bins": _cls([clr[cb(x)] for x in te if x["clearance_m"] < 0.005], y[[x["clearance_m"] < 0.005 for x in te]])}
    # ---- contact stops (rare)
    yc = np.array([x["contact_stop"] for x in te], float)
    out["contact_stop"] = {"heldout_events": int(yc.sum()), "train_events": int(sum(x["contact_stop"] for x in tr)), "geometric_clearance_bins_auc": _auc([clr[cb(x)] for x in te], yc),
                           "note": "too few events for a calibrated model; the learned failure probability's AUC against contact stops alone is reported for reference",
                           "learned_failure_probability_auc": _auc(1 / (1 + np.exp(-net_b(torch.tensor([_features(x) for x in te], dtype=torch.float32)).detach().numpy()[:, 0])), yc)}
    # ---- imagined-transition throughput of this model
    X = torch.randn(65536, len(_features(te[0])))
    thr = {}
    for dev in (["cpu"] + (["cuda"] if torch.cuda.is_available() else [])):
        n, x = net_b.to(dev), X.to(dev)
        with torch.no_grad():
            n(x)
            t0 = time.time()
            for _ in range(20):
                n(x)
            if dev == "cuda":
                torch.cuda.synchronize()
        thr[dev] = float(20 * len(X) / (time.time() - t0))
    out["throughput"] = {"one_step_predictions_per_s": thr, "note": "the network alone, batch 65,536; an imagined skill transition also needs the feasibility check of the action, which is not a network call (see the abstraction timing)"}
    (OUT / "smoke_test.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "learned"}, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "runs"} for k, v in learned.items()}, indent=1))


# ------------------------------------------------------------------------------- the new four- and five-object rows
def _arl_moves(kind="b2"):
    """Unique executed moves of ARL000's closed-loop rows (the two conditions of a task share their first moves: a move
    is counted once per distinct (task, index, state before))."""
    seen, out = set(), []
    for f in sorted((TR / "compose").glob(f"{kind}_*.jsonl")):
        for r in _lines(f):
            for cd, e in r["conditions"].items():
                ms = e.get("moves") or []
                refused_after = {len(ms)} if e.get("end") == "next move not feasible in the observed scene" else set()
                k_ref = [i for i, d in enumerate(e.get("decisions") or []) if d["kind"] == "refusal"]
                n_before = [sum(d["kind"] == "move" for d in e["decisions"][:i]) for i in k_ref]
                for k, m in enumerate(ms):
                    key = (r["id"], k, json.dumps(m.get("state_before")))
                    if key in seen or "state_before" not in m:
                        continue
                    seen.add(key)
                    out.append({"task": r["id"], "n": r["n"], "kind": r["kind"], "condition": cd, "index": k, **m, "next_planned_move_refused": (k + 1) in n_before})
    return out


def _mlp(x):
    import numpy as np
    W = json.loads((TR / "wm" / "mlp_seed0.json").read_text())["layers"]
    h = np.asarray(x, float)
    for k, (w, b) in enumerate(W):
        h = h @ np.asarray(w).T + np.asarray(b)
        if k < len(W) - 1:
            h = h / (1 + np.exp(-h))                                       # SiLU
    return h


def transfer():
    """ARL000's own moves (learned policy, four and five objects, exact poses): what a move does to the other objects,
    and whether the model trained on V2's three-object records ranks the moves that fail here."""
    import re

    import numpy as np
    out = {}
    for kind in ("b2", "expert"):
        M = _arl_moves(kind)
        if not M:
            continue
        other, resid, yaw = [], [], []
        for m in M:
            b, a, i = np.array(m["state_before"]), np.array(m["state_after"]), m["object"]
            other += [float(np.hypot(*(a[j, :2] - b[j, :2]))) for j in range(len(b)) if j != i]
            if m["complete"]:
                resid.append(float(np.hypot(a[i, 0] - m["target"][0], a[i, 1] - m["target"][1])))
                yaw.append(abs(float((a[i, 2] - m["target"][2] + np.pi) % (2 * np.pi) - np.pi)))
        o = np.array(other)
        out[kind] = {"unique_moves": len(M), "completed": int(sum(m["complete"] for m in M)), "monitor_stops": int(sum(bool(m["stop"]) for m in M)), "failed_without_stop": int(sum((not m["complete"]) and not m["stop"] for m in M)),
                     "followed_by_a_refused_next_move": int(sum(m["next_planned_move_refused"] for m in M)),
                     "other_objects": {"observations": len(o), "displacement_mm_median": float(np.median(o) * 1000), "p99_mm": float(np.percentile(o, 99) * 1000), "max_mm": float(o.max() * 1000),
                                       "moved_more_than_1mm": int((o > 0.001).sum()), "moved_more_than_5mm": int((o > 0.005).sum())},
                     "moved_object_residual_mm": {"median": float(np.median(resid) * 1000), "p90": float(np.percentile(resid, 90) * 1000), "max": float(np.max(resid) * 1000)},
                     "moved_object_yaw_error_deg_median": float(np.degrees(np.median(yaw))),
                     "planned_clearance_mm": {"median": float(np.median([m["slack"]["geometry_m"] for m in M if m["slack"].get("geometry_m") is not None]) * 1000),
                                              "below_5mm": int(sum((m["slack"].get("geometry_m") or 1) < 0.005 for m in M)), "below_10mm": int(sum((m["slack"].get("geometry_m") or 1) < 0.010 for m in M))}}
        if kind == "b2":
            X, y, y2, clr = [], [], [], []
            for m in M:
                c = next((e for e in m["slack"].get("candidates", []) if e["id"] == m["candidate"]), None)
                g = re.match(r"a(\d+)_f(\d)_o([+-]\d+)_h([+-]\d+)_t([+-]\d+)", m["candidate"])
                if c is None or not g:
                    continue
                part = (c["grasp_by"] if c["grasp_m"] <= c["place_m"] else c["place_by"])[1]
                X.append(_features({"object": m["name"], "level": "clean", "buffer": m["buffer"], "cand_angle_deg": float(g.group(1)), "cand_h": float(g.group(4)), "clearance_m": min(c["grasp_m"], c["place_m"]), "joint_rad": c["joint_rad"],
                                    "planner_accepts_on_truth": True, "nearest_part": part, "index": m["index"], "scripted": False}))
                y.append(not m["complete"])
                y2.append((not m["complete"]) or m["next_planned_move_refused"])
                clr.append(min(c["grasp_m"], c["place_m"]))
            p = 1 / (1 + np.exp(-_mlp(X)[:, 0]))
            out["transfer_of_the_v2_trained_failure_model"] = {"moves": len(y), "failures": int(sum(y)), "failures_or_refused_next_move": int(sum(y2)), "mean_predicted_failure": float(p.mean()), "observed_failure_rate": float(np.mean(y)),
                                                               "auc_failure_learned": _auc(p, y), "auc_failure_clearance": _auc(-np.array(clr), y), "auc_failure_or_refusal_learned": _auc(p, y2), "auc_failure_or_refusal_clearance": _auc(-np.array(clr), y2),
                                                               "note": "sugar_cube does not occur in the V2 training rows; five-object scenes are outside its distribution"}
    (OUT / "arl000_moves.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def errors():
    """The measured outcome noise of the learned policy on ARL000's suite, for the skill-level abstraction."""
    import numpy as np
    M = _arl_moves("b2")
    done = [m for m in M if m["complete"]]
    e = {"source": "ARL000 closed-loop rows, learned policy (unique moves)", "moves": len(M), "move_failure_rate": float(np.mean([not m["complete"] for m in M])), "steps_per_move": float(np.mean([m["steps"] for m in M])),
         "xy_err_m": [float(np.hypot(m["state_after"][m["object"]][0] - m["target"][0], m["state_after"][m["object"]][1] - m["target"][1])) for m in done],
         "yaw_err_rad": [abs(float((m["state_after"][m["object"]][2] - m["target"][2] + np.pi) % (2 * np.pi) - np.pi)) for m in done]}
    (TR / "wm").mkdir(parents=True, exist_ok=True)
    (TR / "wm" / "errors_b2.json").write_text(json.dumps(e) + "\n")
    print({k: (v if not isinstance(v, list) else (len(v), float(np.median(v)))) for k, v in e.items()})


def abstraction():
    """The skill-level abstraction (the planner's model plus the measured outcome noise) against the full simulator on
    the same 40 scenarios: predicted and observed completion of `once` and `replan`, and whether the abstraction ranks
    the scenarios that fail."""
    import numpy as np
    A = {r["id"]: r for f in sorted((TR / "abstract").glob("*.jsonl")) for r in _lines(f) if r.get("valid")}
    S = {r["id"]: r for f in sorted((TR / "compose").glob("b2_*.jsonl")) for r in _lines(f)}
    ids = sorted(set(A) & set(S))
    ok = lambda e: bool(e.get("complete") and e.get("within_budget", True))      # noqa: E731
    out = {"scenarios": len(ids), "rollouts_per_scenario_and_condition": A[ids[0]]["rollouts"] if ids else None}
    for c in ("once", "replan"):
        p = np.array([A[i][c]["solved"] / A[i]["rollouts"] for i in ids])
        y = np.array([ok(S[i]["conditions"][c]) for i in ids])
        out[c] = {"abstraction_mean_completion_percent": float(p.mean() * 100), "simulator_completion_percent": float(y.mean() * 100), "simulator_completions": int(y.sum()),
                  "auc_abstraction_probability_vs_simulator_outcome": _auc(p, y), "abstraction_refusals_per_100_decisions": float(100 * sum(A[i][c]["refusals"] for i in ids) / max(1, sum(A[i][c]["decisions"] for i in ids))),
                  "abstraction_moves_mean": float(np.mean([A[i][c]["moves_mean"] for i in ids])), "simulator_moves_mean": float(np.mean([len(S[i]["conditions"][c]["moves"]) for i in ids]))}
    d = np.array([(A[i]["replan"]["solved"] - A[i]["once"]["solved"]) / A[i]["rollouts"] for i in ids])
    out["replan_minus_once_points"] = {"abstraction": float(d.mean() * 100), "simulator": float(np.mean([ok(S[i]["conditions"]["replan"]) - ok(S[i]["conditions"]["once"]) for i in ids]) * 100)}
    sim_ref = sum(dd["kind"] == "refusal" for i in ids for dd in S[i]["conditions"]["once"]["decisions"])
    sim_dec = sum(len(S[i]["conditions"]["once"]["moves"]) + sum(dd["kind"] == "refusal" for dd in S[i]["conditions"]["once"]["decisions"]) for i in ids)
    out["simulator_refusals_per_100_decisions_once"] = float(100 * sim_ref / max(1, sim_dec))
    wall = sum(A[i]["wall_s"] for i in ids)
    dec = sum(A[i][c]["decisions"] for i in ids for c in ("once", "replan"))
    out["throughput"] = {"decisions": int(dec), "wall_s": float(wall), "decisions_per_s_one_cpu_process": float(dec / wall), "move_checks": int(sum(A[i]["move_checks"] for i in ids)),
                         "note": "includes the reference search at every replan and the joint-margin inverse kinematics of every new pose; no physics, rendering or policy"}
    (OUT / "abstraction.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def _get(d, path):
    for k in path:
        d = d[k]
    return d if d is not None else float("nan")


if __name__ == "__main__":
    {"audit": audit, "dataset": dataset, "smoke": smoke, "transfer": transfer, "errors": errors, "abstraction": abstraction}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
