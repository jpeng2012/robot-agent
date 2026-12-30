#!/usr/bin/env python3
"""V2-F050 study side: pre-grasp pose uncertainty and failure attribution. (V1 has unrelated files named f050*; this
milestone is v2_f050_*.)

  python v2_f050_study.py offline            re-evaluate F049's refused moves and grasp losses from its recorded rows
  python v2_f050_study.py freeze | tasks | plan | summary

`offline` runs no simulator and no policy. It reads F049's held-out rows (traces/v2/f049/compose) and rebuilds, for
every move refused in the observed scene, the two scenes the move check could have been given:
  estimated   what the observer reported: true poses plus the level's noise. The noise is a pure function of
              (task seed, object, observation index), so it is recomputed exactly, not inferred.
  true        the recorded true poses: an object that has been moved stands at its commanded target plus the recorded
              `achieved_minus_intended`; an object not yet moved stands at its task start pose.
Object sizes are not in the rows; they are static properties of the scene model, read once into
docs/v2_f050/geometry.json. The move check's clearance tests are plain geometry and are replayed with F048's own code on both scenes. Its
joint-margin test needs the robot's kinematic model, which the rows do not contain: `class_from_logs` leaves it open.
`class` adds the kinematic replay (v2_f050_worker.py margins: the model loaded and reset, inverse kinematics only, no
skill, no policy, no episode) when its rows exist."""
import hashlib
import json
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f049_worker as H  # noqa: E402

G, K, M, F40 = H.G, H.K, H.G.M, H.G.F40
B, K35 = M.B, G.K35
W45 = M.Wk
F049 = ROOT / "traces" / "v2" / "f049"
OUT = ROOT / "docs" / "v2_f050"
REFUSED = "next move not feasible in the observed scene"
SLIP = "2 object slip or grasp loss"
OFFLINE_CONDS = ["propagate", "oracle", "reobs"]                        # reobs_verify observes an extra time inside a verification; it repeats reobs and is left out
NEAR_M = 0.002                                                          # a clearance decided by less than this on the true scene is called indeterminate (unlogged drift of unmoved objects is bounded by the monitor's 5 mm)
_wrap = H._wrap


class LogSim:
    """The geometry the move check reads, without a simulator: footprints, grasp candidates, the hand frame."""
    R_down, closing_angle = np.array(W45.TRAIN_R_DOWN), W45.TRAIN_CLOSING_ANGLE
    key, radius, cands = M.MultiSim.key, M.MultiSim.radius, M.MultiSim.cands
    obj = None

    def __init__(self, objs):
        geo = json.loads((OUT / "geometry.json").read_text())           # object sizes are not in F049's rows: static properties of the scene model, read once (no reset, no step)
        self.half = {o: np.asarray(geo["half_extents_m"][o], float) for o in objs}
        for o in objs:                                                  # as M.MultiSim.__init__ registers them for the candidate generator
            s = 2 * self.half[o]
            B.OBJECTS.setdefault(self.key(o), {"shape": "cylinder", "radius": float(max(s[0], s[1]) / 2), "half_h": float(s[2] / 2), "split": "f046"} if M.SHAPE[o] == "cylinder"
                                 else {"shape": "box", "half": (s / 2).tolist(), "split": "f046"})
        self.close_hand = self.R_down.T @ np.array([np.cos(self.closing_angle), np.sin(self.closing_angle), 0.0])


def model(t):
    sim = LogSim(t["objects"])
    period = []
    for o in t["objects"]:
        order = G.R41.symmetry_order(M.SHAPE[o], sim.half[o])
        period.append(2 * np.pi / order if order else None)
    obs = types.SimpleNamespace(rest_z=[float(W45.TRAIN_TABLE_Z + sim.half[o][2]) for o in t["objects"]], period=period,
                                goal_yaw=[float(t["yaw"][i] + t["dest"][i]["yaw"]) for i in range(len(t["objects"]))])
    return G.UModel(sim, t, obs)


def estimate(m, t, truth, level, k):
    """The observer's report of `truth` at observation index k (G.Observer.__call__, recomputed)."""
    sx, syaw = G.LEVELS[level]
    out = []
    for j, (x, y, yaw, _) in enumerate(truth):
        u = F40.unit_noise(t["seed"] * 10 + j, 0, k)
        yj, p = yaw + syaw * u[3], m.obs.period[j]
        if p is not None:
            yj = F40.nearest_branch((yj + p / 2) % p - p / 2, m.obs.goal_yaw[j], p)
        out.append((float(x + sx * u[0]), float(y + sx * u[1]), float(yj), 0))
    return tuple(out)


def scenes(m, t, e, upto, level):
    """True scene after the first `upto` recorded moves, the same with every placement exactly on target, and checks
    of the reconstruction against the record (the recomputed noise must equal each move's recorded pre-grasp error)."""
    truth = [(float(t["start"][j][0]), float(t["start"][j][1]), float(t["yaw"][j]), 0) for j in range(m.n)]
    ideal, steps, worst = list(truth), e["plans"][0]["steps"], 0.0
    sx = G.LEVELS[level][0]
    for p, mv in enumerate(e["moves"][:upto]):
        i, tgt = mv["object"], steps[p]["target"]
        assert steps[p]["object"] == i
        u = F40.unit_noise(t["seed"] * 10 + i, 0, p)
        worst = max(worst, float(np.hypot(sx * u[0] - mv["pre_grasp_error"][0], sx * u[1] - mv["pre_grasp_error"][1])))
        if "achieved_minus_intended" in mv:
            a = mv["achieved_minus_intended"]
            truth[i] = (tgt[0] + a[0], tgt[1] + a[1], tgt[2] + a[2], 0)
        ideal[i] = (float(tgt[0]), float(tgt[1]), float(tgt[2]), 0)
    return tuple(truth), tuple(ideal), worst


def slack(m, i, centre, u, st):
    """Smallest clearance (m) of object i's body and open hand (closing axis u) at `centre` from the other objects:
    the quantity UModel.clear thresholds at zero."""
    v, c, out = np.array([-u[1], u[0]]), np.asarray(centre[:2], float), np.inf
    for j in range(m.n):
        if j != i:
            d = np.asarray(st[j][:2]) - c
            out = min(out, float(np.linalg.norm(d) - (m.rad[i] + m.rad[j] + M.BODY_GAP_M)), max(float(abs(d @ u) - (M.FINGER_REACH_M + m.rad[j])), float(abs(d @ v) - (M.HAND_HALF_M + m.rad[j]))))
    return out


def check(m, i, st, tgt):
    """The move check's geometry per candidate on scene `st`: transport, grasp and placement clearance (with slack)."""
    src = st[i]
    carry = float(np.hypot(tgt[0] - src[0], tgt[1] - src[1]))
    D, rows = K.rz(tgt[2] - src[2]), []
    for c in m.cands[i]:
        _, gR = m._hand(i, src, c)
        u = (gR @ m.sim.close_hand)[:2]
        u = u / np.linalg.norm(u)
        u2 = (D @ np.array([u[0], u[1], 0.0]))[:2]
        g, p = slack(m, i, src, u, st), slack(m, i, tgt, u2, st)
        assert (g >= 0) == m.clear(i, src, u, st) and (p >= 0) == m.clear(i, tgt, u2, st)
        rows.append({"id": c["id"], "grasp_slack_m": g, "placement_slack_m": p})
    binned = {"transport": int(carry < K35.MIN_TRANSPORT_M), "grasp_clearance": 0, "placement_clearance": 0, "joint_margin": 0, "candidates": len(rows)}
    if not binned["transport"]:
        for r in rows:
            binned["grasp_clearance" if r["grasp_slack_m"] < 0 else "placement_clearance" if r["placement_slack_m"] < 0 else "joint_margin"] += 1
    best = max(min(r["grasp_slack_m"], r["placement_slack_m"]) for r in rows)
    return {"carry_m": carry, "binned": binned, "best_clearance_slack_m": best, "clearance_passes": [r["id"] for r in rows if min(r["grasp_slack_m"], r["placement_slack_m"]) >= 0 and not binned["transport"]], "candidates": rows}


def _rows(level):
    return [json.loads(x) for f in sorted((F049 / "compose").glob(f"{level}_[0-9].jsonl")) for x in f.read_text().splitlines() if x.strip()]


def _margins():
    """The kinematic replay's rows (v2_f050_worker.py margins), if it has been run."""
    f = ROOT / "traces" / "v2" / "f050" / "margins.jsonl"
    return {(r["id"], r["level"], r["condition"]): r for r in map(json.loads, f.read_text().splitlines())} if f.exists() else {}


def refusals(levels=("L3", "L2"), conds=OFFLINE_CONDS):
    tasks = {t["id"]: t for t in json.loads((F049 / "tasks" / "compose.json").read_text())}
    out = []
    for level in levels:
        for r in _rows(level):
            t = tasks[r["id"]]
            for cond in conds:
                e = r["conditions"].get(cond)
                if not e or not e.get("valid") or e.get("end") != REFUSED:
                    continue
                m, ref = model(t), e["refusals"][0]
                n, i = ref["after_moves"], ref["object"]
                tgt = e["plans"][0]["steps"][n]["target"]
                assert e["plans"][0]["steps"][n]["object"] == i and len(e["moves"]) == n
                truth, ideal, worst = scenes(m, t, e, n, level)
                est = estimate(m, t, truth, level, n)
                ce, ct, ci = check(m, i, est, tgt), check(m, i, truth, tgt), check(m, i, ideal, tgt)
                rec = {"id": r["id"], "kind": r["kind"], "level": level, "condition": cond, "after_moves": n, "object": i, "name": t["objects"][i], "target_is_buffer": bool(e["plans"][0]["steps"][n]["buffer"]),
                       "logged_checks": ref["checks"], "replayed_checks_on_estimate": ce["binned"], "replay_matches_log": ce["binned"] == ref["checks"], "noise_reconstruction_error_m": worst,
                       "estimate_error": [{"object": j, "xy_m": float(np.hypot(est[j][0] - truth[j][0], est[j][1] - truth[j][1])), "yaw_rad": float(abs(_wrap(est[j][2] - truth[j][2])))} for j in range(m.n)],
                       "earlier_placements": [{"object": mv["object"], "xy_err_m": mv.get("xy_err_m"), "scored_ok": bool(mv["complete"]), "reason": (mv.get("skill_b") or {}).get("reason")} for mv in e["moves"]],
                       "estimate": {k: ce[k] for k in ("carry_m", "best_clearance_slack_m", "clearance_passes")}, "truth": {k: ct[k] for k in ("carry_m", "binned", "best_clearance_slack_m", "clearance_passes")},
                       "truth_if_placements_exact": {k: ci[k] for k in ("binned", "best_clearance_slack_m", "clearance_passes")},
                       "object_satisfied_in_truth": bool(m.satisfied(i, truth))}
                s, mar = rec["truth"]["best_clearance_slack_m"], _margins().get((r["id"], level, cond))
                rec["stage_on_estimate"] = "transport" if ce["binned"]["transport"] else "joint margin" if ce["binned"]["joint_margin"] else "clearance"
                rec["truth"]["transport_slack_m"] = ct["carry_m"] - K35.MIN_TRANSPORT_M
                rec["estimate"]["transport_slack_m"] = ce["carry_m"] - K35.MIN_TRANSPORT_M
                rec["kinematic_replay"] = None if mar is None else {"joint_margin_rad": mar["truth"]["joint_margin_rad"], "feasible_candidates": mar["truth"]["feasible_candidates"], "move_check_on_truth": mar["truth"]["option"],
                                                                    "move_check_on_estimate": mar["estimate"]["option"], "start_pose_drift_m": mar["start_pose_drift_m"]}
                passes_logs = bool(ct["clearance_passes"]) and not ct["binned"]["transport"]
                near = (abs(s) < NEAR_M and not ct["binned"]["transport"]) or abs(rec["truth"]["transport_slack_m"]) < NEAR_M
                rec["class_from_logs"] = "indeterminate (decided by under 2 mm)" if near else "genuine" if not passes_logs else "passes transport and clearance on the true scene; joint margin not in the logs"
                rec["class"] = rec["class_from_logs"] if near or not passes_logs else "indeterminate (no kinematic replay)" if mar is None else "false rejection" if mar["truth"]["option"] is not None else "genuine (joint margin)"
                missed = [p for p in rec["earlier_placements"] if p["xy_err_m"] is not None and p["xy_err_m"] > K35.REGION_RADIUS_M]
                rec["cause"] = ("an earlier placement missed its target by more than 2 cm" if rec["class"].startswith("genuine") and missed else
                                "observation noise on the scene" if rec["class"] == "false rejection" else "undetermined")
                out.append(rec)
    return out


def grasp_moves(levels=("L3",), conds=OFFLINE_CONDS):
    """Every grasped move of the composition rows with what is recorded about its grasp: the pre-grasp error resolved
    along the hand's closing axis and along the pads, the hand's own position error at the grasp, how far the object
    moved while being grasped, and whether it was later lost."""
    tasks = {t["id"]: t for t in json.loads((F049 / "tasks" / "compose.json").read_text())}
    out = []
    for level in levels:
        for r in _rows(level):
            t = tasks[r["id"]]
            for cond in conds:
                e = r["conditions"].get(cond)
                if not e or not e.get("valid"):
                    continue
                m = model(t)
                for p, mv in enumerate(e.get("moves", [])):
                    i, pe = mv["object"], mv["pre_grasp_error"]
                    c = next(c for c in m.cands[i] if c["id"] == mv["candidate"])
                    truth, _, _ = scenes(m, t, e, p, level)
                    est = (truth[i][0] + pe[0], truth[i][1] + pe[1], truth[i][2] + pe[2])
                    _, gR = m._hand(i, est, c)
                    u = (gR @ m.sim.close_hand)[:2]
                    u = u / np.linalg.norm(u)
                    v = np.array([-u[1], u[0]])
                    reason = (mv.get("skill_b") or {}).get("reason")
                    out.append({"id": r["id"], "level": level, "condition": cond, "move": p, "object": i, "name": t["objects"][i], "candidate": mv["candidate"], "grasped": bool(mv["grasped"]),
                                "lost": bool(reason == SLIP), "reason": reason, "stop": mv.get("stop"), "pre_xy_m": float(np.hypot(pe[0], pe[1])), "pre_along_closing_m": float(abs(np.dot(pe[:2], u))),
                                "pre_along_pads_m": float(abs(np.dot(pe[:2], v))), "pre_yaw_rad": float(abs(pe[2])), "hand_pos_err_m": mv["skill_a"]["pos_err_m"],
                                "object_moved_in_grasp_m": (mv.get("held") or {}).get("object_moved_in_grasp_m"), "half_along_pads_m": float(m.sim.half[t["objects"][i]][0]),
                                "neighbour_slack_m": slack(m, i, truth[i], u, truth), "xy_err_m": mv.get("xy_err_m")})
    return out


def offline():
    OUT.mkdir(parents=True, exist_ok=True)
    refs, grasps = refusals(), grasp_moves(("L3", "L2"))
    doc = {"feature": "V2-F050", "step": "offline attribution from F049's recorded rows; no simulator, no policy", "near_m": NEAR_M, "refusals": refs, "grasp_moves": grasps,
           "refusal_counts": {f"{lv}:{c}": dict(Counter(r["class"] for r in refs if r["level"] == lv and r["condition"] == c)) for lv in ("L3", "L2") for c in OFFLINE_CONDS},
           "refusal_counts_from_logs_alone": {f"{lv}:{c}": dict(Counter(r["class_from_logs"] for r in refs if r["level"] == lv and r["condition"] == c)) for lv in ("L3", "L2") for c in OFFLINE_CONDS},
           "validation": {"refusals": len(refs), "replay_matches_log": int(sum(r["replay_matches_log"] for r in refs)), "largest_noise_reconstruction_error_m": max([r["noise_reconstruction_error_m"] for r in refs] or [0.0])}}
    (OUT / "offline.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    print(json.dumps({k: doc[k] for k in ("refusal_counts", "refusal_counts_from_logs_alone", "validation")}, indent=1))
    return doc



# ------------------------------------------------------------------------------------------------ controlled experiment
TRACES = ROOT / "traces" / "v2" / "f050"
KINDS = ["swap", "cycle", "crowded"]
COMPOSE = {"first": 474000, "stride": 100, "per_kind": 10,
           "phase_1": {"L3": ["propagate", "oracle"]},
           "phase_2": {"L3": ["reobs_scene", "reobs_targeted", "replan_control"], "L2": ["propagate", "oracle", "reobs_scene", "reobs_targeted", "replan_control"],
                       "L0": ["propagate", "reobs_scene", "reobs_targeted"], "L1": ["propagate", "reobs_scene", "reobs_targeted"]},
           "phase_2_if_oracle_gives_little": {"L0": ["propagate"]}}
GATES = {
    "A_min_classified": 0.75,
    "A": "failure attribution, from F049's recorded rows (docs/v2_f050/offline.json; computed BEFORE this protocol was frozen, on evidence that already existed - not a held-out gate): every refusal's replayed check on the reconstructed "
         "estimate equals the check recorded at the time, and at least 75% of the 12 refusals of F049's oracle condition at L3 are classified as a false rejection or as genuine (not indeterminate). On the new held-out runs every refusal "
         "is classified online by the move check repeated on the true scene after the episode has ended, and reported",
    "stop_oracle_points": 15.0,
    "stop": "phase 1 runs propagate and the oracle at L3. If the oracle does not complete at least 15 points more tasks than propagate, pre-grasp observation is not the bottleneck: no re-observation condition is run, Gates B and C are "
            "reported as not met, and the remaining failures are attributed from the recorded rows",
    "B_max_error_ratio": 0.5,
    "B": "observation correction, L3: the pre-grasp position error of the object about to be grasped (per move, harness record) under reobs_scene has a median at most half of propagate's, and the per-task mean is lower with the paired 95% "
         "interval below 0. reobs_targeted, L2 and the share of camera measurements that succeeded are reported",
    "C_min_gain_points_L3": 15.0, "C_max_loss_points_L2": 5.0,
    "C": "execution benefit, three-object tasks within 750 steps, reobs_scene against propagate (F049's clean baseline) on the same tasks: at L3 at least 15 points more tasks completed with the paired 95% interval above 0, and at L2 not "
         "more than 5 points fewer. reobs_scene is the primary deployable condition (it differs from the baseline only in the observations). reobs_targeted is reported against propagate and against replan_control (which "
         "separates the cameras from the replan). False refusals, genuine refusals, grasp losses and move success are reported separately per condition",
    "D": "observation integrity: the leak tests pass (the camera update does not change when the true pose changes under fixed depth points; the oracle's observation does); every deployable row was observed at the task's noise level; "
         "fields computed from the true scene are named harness_* and are written only after the episode's last decision",
    "E_max_exact_loss_tasks": 2, "E_max_contact_stop_rate": 0.03,
    "E": "safety and regression: monitor, command range and step budgets unchanged; at exact poses reobs_scene completes at most 2 tasks fewer than propagate on the same tasks; contact or displacement stops in at most 3% of exact-pose "
         "episodes; no completed episode exceeds 750 steps; V2 tests pass; earlier checkpoint and evidence hashes unchanged"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _S39():
    import v2_f039_study as S39
    return S39


def med(v):
    return float(np.median(v)) if len(v) else None


def _jsonl(pattern):
    return [json.loads(x) for f in sorted(TRACES.glob(pattern)) for x in f.read_text().splitlines() if x.strip()]


def _dev():
    out = {"v0 (first design, stopped)": "the first development run used F049's on_table_estimate and per-step re-checks of a plan made on the synthetic observation: the camera fit failed on 11 of 24 resting objects (stray silhouette "
                                         "pixels above the top face), and a refreshed pose could make the stale plan's next step fail the minimum-carry rule. The camera fit was gated to the known top height (36 of 36 measured, largest "
                                         "error 3.1 mm on 12 development scenes) and the conditions were redefined (reobs_scene, reobs_targeted with one replan, replan_control). Rows under dev/v0"}
    for name in ("expert_L3", "learned_L3", "learned_L0"):
        rs = [r for r in _jsonl(f"dev/{name}.jsonl") if all(e.get("valid") for e in r["conditions"].values())]
        if rs:
            out[name] = {"tasks": len(rs), "conditions": {c: _stats([r["conditions"][c] for r in rs]) for c in rs[0]["conditions"]}}
    return out


def protocol():
    import v2_f050_worker as W
    off = json.loads((OUT / "offline.json").read_text())
    return {
        "feature": "V2-F050", "naming": "V1 has unrelated files f050*; this milestone is v2_f050_* and docs/v2_f050",
        "question": "do pre-grasp pose errors cause false feasibility refusals and grasp failures, and does targeted re-observation improve execution without retraining",
        "setup": "F049's observation-only executor and propagation of the pre-grasp estimate through the grasp, F047's nominal planner and tasks, F048's observer, F046's simulator on F045's counter setup (monitor, 3 cm command range); "
                 "frozen joint_s1000; nothing is trained",
        "offline_attribution": {"what": __doc__, "file": "docs/v2_f050/offline.json", "sha256": sha(OUT / "offline.json"), "geometry_sha256": sha(OUT / "geometry.json"), "counts": off["refusal_counts"],
                                "counts_from_logs_alone": off["refusal_counts_from_logs_alone"], "validation": off["validation"], "kinematic_replay": W.__doc__.split("`margins`")[1].split("`compose`")[0].strip(),
                                "mechanism_established_before_the_intervention": "at L3 in F049's oracle condition 7 of 12 refusals pass the move check on the true scene, 3 fail it because an earlier grasp was lost and the object "
                                                                                 "dropped off target, 2 are decided by under 2 mm; grasp losses rise with the pre-grasp position error (none of 397 grasps under 10 mm, 10 of 12 above 20 mm)"},
        "conditions": W.__doc__.split("The conditions differ only in where the PRE-GRASP object poses come from:")[1].split("Ground truth is read")[0].strip(),
        "observation_models": {"synthetic": G.Observer.__doc__, "camera": {"estimate": W.table_estimate.__doc__, "points": H.CamSim.object_points.__doc__, "cameras": list(H.CAMERAS), "image": list(H.CAMERA_HW), "min_points": H.MIN_POINTS,
                                                                           "z_above_m": W.Z_ABOVE_M, "z_below_m": W.Z_BELOW_M, "top_percentile": W.TOP_PCT},
                               "labels": "the camera pathway is rendered depth with a privileged object mask, known footprint and known height; a cylinder's yaw is unobserved; it costs no step and the arm does not move to look. It is an "
                                         "implementable measurement, not a demonstrated visual estimator. replan_control's second look is a second independent synthetic draw and is not a perception result",
                               "held_object": "propagation of the pre-grasp estimate in every condition (F049's `propagate`); F049's post-grasp camera measurement is not used, so differences come from the pre-grasp poses only"},
        "executor": W.run.__doc__, "replans": W.MAX_REPLANS, "composition": COMPOSE, "official_horizon": W.OFFICIAL_HORIZON,
        "metrics": {"false refusal": "an episode ends on a refused move, and the same move check on the true scene (harness, after the fact) finds a feasible candidate", "genuine refusal": "the check on the true scene also refuses",
                    "grasp loss": "a grasped move whose placement the harness attributes to object slip or grasp loss", "pre-grasp error": "estimate minus truth of the object about to be grasped, recorded per move",
                    "completion": "all three goals met in the true scene within 750 steps"},
        "seeds": {"development": "470000-470999", "composition": "474000 + 100 k + i (k = kind index); new tasks: F049's tasks (464000...) were used for the offline attribution and are not reused"},
        "development_findings": _dev(), "gates": GATES, "analysis": "counts with Wilson 95% intervals; paired bootstrap differences over tasks; one realization per task, condition and level; runs are not bit-identical across conditions"}


def freeze():
    p = OUT / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    p.write_text(json.dumps(protocol(), indent=1, default=float) + "\n")
    print("frozen", sha(p))


def tasks():
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    ts = [t for i, k in enumerate(KINDS) for t in (H.F.task(COMPOSE["first"] + COMPOSE["stride"] * i + j, k) for j in range(COMPOSE["per_kind"])) if t is not None]
    (TRACES / "tasks" / "compose.json").write_text(json.dumps(ts, indent=1) + "\n")
    out = {"compose": {"tasks": len(ts), "sha256": sha(TRACES / "tasks" / "compose.json"), "by_kind": dict(Counter(t["kind"] for t in ts)), "ids": [t["id"] for t in ts]}}
    (OUT / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["compose"]["by_kind"]), out["compose"]["sha256"])


def _done(e):
    return float(bool(e.get("complete") and e.get("within_official_horizon")))


def _false(e):
    return float(bool(e.get("refusals")) and e["refusals"][0].get("harness_move_check_on_truth") is not None)


def _lost(e):
    return float(any((m.get("skill_b") or {}).get("reason") == SLIP for m in e.get("moves", [])))


def _pre(e):
    return [float(np.hypot(*m["pre_grasp_error"][:2])) for m in e.get("moves", [])]


CONTACT = ("contact with another object", "another object displaced", "robot contact with the kitchen")


def _stats(es):
    S39 = _S39()
    mv = [m for e in es for m in e.get("moves", [])]
    gr = [m for m in mv if m.get("grasped")]
    cam = [c for e in es for c in e.get("camera", [])]
    ref = [e["refusals"][0] for e in es if e.get("refusals")]
    after = [float(np.hypot(*x[:2])) for c in cam for j, x in zip(c["asked"], c["error_after"]) if j in c["measured"]]
    return {"tasks": len(es), "complete_within_750": S39._rate(sum(_done(e) for e in es), len(es)), "ends": dict(Counter(str(e.get("end")) for e in es)),
            "abstained": int(sum(e.get("end") == "abstain" for e in es)), "abstained_but_plan_exists_on_truth": int(sum(e.get("end") == "abstain" and e.get("harness_plan_on_truth") == "SELECT" for e in es)),
            "refusals": {"episodes": len(ref), "false": int(sum(r.get("harness_move_check_on_truth") is not None for r in ref)), "genuine": int(sum(r.get("harness_move_check_on_truth") is None for r in ref)),
                         "genuine_after_a_lost_or_missed_placement": int(sum(e["refusals"][0].get("harness_move_check_on_truth") is None and any(not m.get("complete") for m in e["moves"]) for e in es if e.get("refusals")))},
            "moves": len(mv), "moves_scored_ok": int(sum(bool(m.get("complete")) for m in mv)), "grasped": len(gr), "no_grasp": len(mv) - len(gr),
            "grasp_losses": int(sum((m.get("skill_b") or {}).get("reason") == SLIP for m in gr)), "episodes_with_a_grasp_loss": int(sum(_lost(e) for e in es)),
            "failed_moves": dict(Counter(str(m.get("stop") or (m.get("skill_b") or {}).get("reason") or ("no stable grasp" if not m.get("grasped") else "off target")) for m in mv if not m.get("complete"))),
            "pre_grasp_error_mm": {"median": med([1000 * x for e in es for x in _pre(e)]), "q90": (float(np.percentile([1000 * x for e in es for x in _pre(e)], 90)) if mv else None), "max": max([1000 * x for e in es for x in _pre(e)] or [None])},
            "pre_grasp_yaw_error_deg_median": med([abs(np.degrees(m["pre_grasp_error"][2])) for m in mv]),
            "placement_error_mm_median": med([1000 * m["xy_err_m"] for m in mv if m.get("xy_err_m") is not None]),
            "camera": {"looks": len(cam), "objects_asked": int(sum(len(c["asked"]) for c in cam)), "objects_measured": int(sum(len(c["measured"]) for c in cam)), "error_after_mm_median": med([1000 * x for x in after]),
                       "error_after_mm_max": max([1000 * x for x in after] or [None])} if cam else None,
            "replans": int(sum(e.get("replans", 0) for e in es)), "monitor_stops": int(sum(e.get("end") == "monitor stop" for e in es)),
            "contact_stops": int(sum(any(str(m.get("stop") or "").startswith(CONTACT) for m in e.get("moves", [])) for e in es)),
            "steps_median": med([e["steps"] for e in es if e.get("complete")]), "steps_max": max([e["steps"] for e in es if e.get("complete")] or [0]), "over_750": int(sum(bool(e.get("complete")) and not e.get("within_official_horizon") for e in es))}


def _level(lv):
    """Rows of a level merged over the two phases: {task id: {condition: episode}} for tasks valid in every condition."""
    by = {}
    for r in _jsonl(f"compose/{lv}_[0-9].jsonl") + _jsonl(f"compose2/{lv}_[0-9].jsonl"):
        by.setdefault(r["id"], {}).update(r["conditions"])
    return {k: v for k, v in by.items() if all(e.get("valid") for e in v.values())}


def _pairs(rows, conds, f):
    S39 = _S39()
    cmp = (("oracle", "propagate"), ("reobs_scene", "propagate"), ("reobs_targeted", "propagate"), ("replan_control", "propagate"), ("reobs_targeted", "replan_control"), ("oracle", "reobs_scene"), ("reobs_scene", "reobs_targeted"))
    return {f"{a} - {b}": S39.paired([f(r[a]) for r in rows], [f(r[b]) for r in rows]) for a, b in cmp if a in conds and b in conds}


def plan():
    """Phase 2's condition lists, from the frozen stop rule applied to phase 1 (propagate and the oracle at L3)."""
    rows = list(_level("L3").values())
    d = _S39().paired([_done(r["oracle"]) for r in rows], [_done(r["propagate"]) for r in rows])
    little = bool(d["estimate"] < GATES["stop_oracle_points"])
    out = {"oracle_minus_propagate_L3_points": d, "oracle_gives_little": little, "conditions": COMPOSE["phase_2_if_oracle_gives_little"] if little else COMPOSE["phase_2"]}
    (TRACES / "compose_plan.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, default=float))


def summary():
    S39, Gt = _S39(), GATES
    off = json.loads((OUT / "offline.json").read_text())
    orc = [r for r in off["refusals"] if r["level"] == "L3" and r["condition"] == "oracle"]
    out = {"feature": "V2-F050", "gates": Gt, "offline": {k: off[k] for k in ("refusal_counts", "refusal_counts_from_logs_alone", "validation")}}
    classified = sum(r["class"] in ("false rejection", "genuine", "genuine (joint margin)") for r in orc)
    gates = {"A_failure_attribution": {"refusals_oracle_L3": len(orc), "false_rejection": int(sum(r["class"] == "false rejection" for r in orc)), "genuine": int(sum(r["class"].startswith("genuine") for r in orc)),
                                       "indeterminate": len(orc) - classified, "classified_share": classified / max(len(orc), 1), "replay_matches_log": f'{off["validation"]["replay_matches_log"]} of {off["validation"]["refusals"]}',
                                       "evaluated": "before the freeze, on F049's recorded rows", "pass": bool(classified / max(len(orc), 1) >= Gt["A_min_classified"] and off["validation"]["replay_matches_log"] == off["validation"]["refusals"])}}
    comp, bad_level = {}, 0
    for lv in ("L0", "L1", "L2", "L3"):
        by = _level(lv)
        if not by:
            continue
        rows = list(by.values())
        conds = [c for c in ("propagate", "oracle", "reobs_scene", "reobs_targeted", "replan_control") if all(c in r for r in rows)]
        d = {"tasks": len(rows), "conditions": {c: _stats([r[c] for r in rows]) for c in conds}, "reset_identical": int(sum(len({r[c]["reset_hash"] for c in conds}) == 1 for r in rows)),
             "paired_points": {"completion": _pairs(rows, conds, _done), "false_refusal_episodes": _pairs(rows, conds, _false), "episodes_with_a_grasp_loss": _pairs(rows, conds, _lost)}}
        both = lambda a, b: [r for r in rows if r[a].get("moves") and r[b].get("moves")]     # noqa: E731  (S39.paired multiplies by 100: metres x 10 gives millimetres)
        d["paired_pre_grasp_error_mm"] = {f"{a} - propagate": S39.paired([10 * float(np.mean(_pre(r[a]))) for r in both(a, "propagate")], [10 * float(np.mean(_pre(r["propagate"]))) for r in both(a, "propagate")])
                                          for a in ("reobs_scene", "reobs_targeted", "replan_control") if a in conds}
        bad_level += sum(r[c].get("observer_level") != lv for r in rows for c in conds if c != "oracle")
        comp[lv] = d
    out["composition"] = comp
    stop = json.loads((TRACES / "compose_plan.json").read_text()) if (TRACES / "compose_plan.json").exists() else None
    out["stop_rule"] = stop
    L3, L2, L0 = comp.get("L3", {}), comp.get("L2", {}), comp.get("L0", {})
    if "reobs_scene" in L3.get("conditions", {}):
        a, b = L3["conditions"]["reobs_scene"]["pre_grasp_error_mm"]["median"], L3["conditions"]["propagate"]["pre_grasp_error_mm"]["median"]
        pe = L3["paired_pre_grasp_error_mm"]["reobs_scene - propagate"]
        gates["B_observation_correction"] = {"median_mm": {"reobs_scene": a, "propagate": b}, "ratio": a / b, "paired_mean_difference_mm": pe, "pass": bool(a / b <= Gt["B_max_error_ratio"] and pe["ci95"][1] < 0)}
        p3, p2 = L3["paired_points"]["completion"]["reobs_scene - propagate"], L2.get("paired_points", {}).get("completion", {}).get("reobs_scene - propagate")
        gates["C_execution_benefit"] = {"reobs_scene_minus_propagate_L3": p3, "reobs_scene_minus_propagate_L2": p2,
                                        "pass": bool(p3["estimate"] >= Gt["C_min_gain_points_L3"] and p3["ci95"][0] > 0 and p2 is not None and p2["estimate"] >= -Gt["C_max_loss_points_L2"])}
    else:
        gates["B_observation_correction"] = gates["C_execution_benefit"] = {"pass": False, "reason": "not run: the stop rule ended the experiment after phase 1"}
    gates["D_observation_integrity"] = {"deployable_rows_not_observed_at_the_task_level": int(bad_level), "leak_tests": "tests/test_v2_f050.py::test_camera_update_does_not_read_the_true_pose, tests/test_v2_f049.py::"
                                        "test_deployable_modes_do_not_read_the_true_pose, tests/test_v2_f048.py::test_planning_reads_only_the_observation", "pass": bool(bad_level == 0)}
    if L0:
        c0 = L0["conditions"]
        loss = c0["propagate"]["complete_within_750"]["k"] - c0.get("reobs_scene", c0["propagate"])["complete_within_750"]["k"]
        eps = sum(v["tasks"] for v in c0.values())
        contact = sum(v["contact_stops"] for v in c0.values())
        over = sum(v["over_750"] for d in comp.values() for v in d["conditions"].values())
        gates["E_safety_regression"] = {"exact": {c: v["complete_within_750"] for c, v in c0.items()}, "exact_contact_stops": f"{contact} of {eps}", "completed_over_750_steps": int(over),
                                        "contact_stops_by_level": {lv: {c: v["contact_stops"] for c, v in d["conditions"].items()} for lv, d in comp.items()},
                                        "monitor_stops_by_level": {lv: {c: v["monitor_stops"] for c, v in d["conditions"].items()} for lv, d in comp.items()},
                                        "pass": bool(loss <= Gt["E_max_exact_loss_tasks"] and contact / max(eps, 1) <= Gt["E_max_contact_stop_rate"] and over == 0)}
    out["gate_results"] = gates
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(gates, indent=1, default=float))


if __name__ == "__main__":
    {"offline": offline, "freeze": freeze, "tasks": tasks, "plan": plan, "summary": summary}[sys.argv[1]](*sys.argv[2:])
