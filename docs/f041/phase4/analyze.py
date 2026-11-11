import json, collections
J = [f"j{i}" for i in range(1, 8)]
order = ['lateral','transit','descend','approach','close','pull','open','backoff','retreat','settle']
NEAR = 0.02
out = {}
for B in ("v1", "v2"):
    for s in (15, 1, 3):
        r = json.load(open(f"traces/f041_diag/{B}/e1/seed_{s}.json")); tr = r["trace"]
        e0 = json.load(open(f"traces/f041_drawer_v1/e0/seed_{s}.json"))
        roll = e0["grasp_roll"]; segq = {k: v["q_end"] for k, v in e0["reach"][roll]["segments"].items()}
        rec = {"min_margin_per_joint": {}, "near_steps_per_joint": {}, "near_phases_per_joint": {}, "side_per_joint": {}}
        for ji in range(7):
            ml = [min(t["margin_lower"][ji], t["margin_upper"][ji]) for t in tr]
            k = min(range(len(tr)), key=lambda i: ml[i])
            rec["min_margin_per_joint"][J[ji]] = round(ml[k], 4)
            rec["side_per_joint"][J[ji]] = "lower" if tr[k]["margin_lower"][ji] < tr[k]["margin_upper"][ji] else "upper"
            near = [t for t, m in zip(tr, ml) if m < NEAR]
            rec["near_steps_per_joint"][J[ji]] = len(near)
            rec["near_phases_per_joint"][J[ji]] = dict(collections.Counter(t["phase"] for t in near))
        # executed q at segment ends vs scratch-IK q_end
        ends = {}
        for p in ("lateral", "transit", "descend", "approach", "pull", "backoff", "retreat"):
            idx = [i for i, t in enumerate(tr) if t["phase"] == p]
            if idx and p in segq:
                qe = tr[idx[-1]]["q"]; qi = segq[p]
                ends[p] = {"exec_q": qe, "ik_q": [round(v, 4) for v in qi], "max_abs_diff": round(max(abs(a - b) for a, b in zip(qe, qi)), 3)}
        pull = [t for t in tr if t["phase"] == "pull"]
        first = next(t["t_env_diag"] for t in tr if t["native_success"])
        dists = [t["arm_env_dist"] for t in tr if t["arm_env_dist"] is not None]
        closest = min((t for t in tr if t["arm_env_dist"] is not None), key=lambda t: t["arm_env_dist"])
        rec.update({"first_native_success_t_env": first, "pull_min_pads": min(t["pad_handle_contacts"] for t in pull),
                    "pull_no_pad_steps": sum(t["pad_handle_contacts"] == 0 for t in pull),
                    "pull_max_rot_err_rad": round(max(t["rot_err_to_grasp_rad"] or 0 for t in pull), 4),
                    "approach_max_rot_err_rad": round(max(t["rot_err_to_grasp_rad"] or 0 for t in tr if t["phase"] == "approach"), 4),
                    "pull_lateral_dev_m": round(max(((t["eef"][0] - pull[0]["eef"][0]) ** 2 + (t["eef"][2] - pull[0]["eef"][2]) ** 2) ** 0.5 for t in pull), 4),
                    "bar_to_eef_max_m_pull": round(max(sum((a - b) ** 2 for a, b in zip(t["eef"], t["bar"])) ** 0.5 for t in pull), 4),
                    "min_arm_env_dist_m": round(min(dists), 4), "closest_pair": closest["arm_env_pair"], "closest_phase": closest["phase"],
                    "min_arm_env_by_phase": {p: round(min([t["arm_env_dist"] for t in tr if t["phase"] == p and t["arm_env_dist"] is not None] or [9]), 4) for p in order},
                    "segment_end_q_vs_ik": ends, "events": [e["event"] for e in r["events"]], "success": r["success"], "final_frac": round(r["privileged_after"]["opening_fraction"], 4)})
        out[f"{B}_seed{s}"] = rec
json.dump(out, open("traces/f041_diag/analysis.json", "w"), indent=1)
for k, v in out.items():
    print(k, "first", v["first_native_success_t_env"], "success", v["success"], "final", v["final_frac"], "events", v["events"])
    print("   min margin", v["min_margin_per_joint"], "side", {j: s for j, s in v["side_per_joint"].items() if v["min_margin_per_joint"][j] < 0.1})
    print("   near(<0.02) steps", {j: (n, v["near_phases_per_joint"][j]) for j, n in v["near_steps_per_joint"].items() if n})
    print("   pads min", v["pull_min_pads"], "nopad", v["pull_no_pad_steps"], "pull rot err", v["pull_max_rot_err_rad"], "approach rot err", v["approach_max_rot_err_rad"], "pull lateral dev", v["pull_lateral_dev_m"], "bar-eef", v["bar_to_eef_max_m_pull"])
    print("   min arm-env", v["min_arm_env_dist_m"], v["closest_pair"], v["closest_phase"], v["min_arm_env_by_phase"])
    print("   segment end exec vs IK max|dq|", {p: e["max_abs_diff"] for p, e in v["segment_end_q_vs_ik"].items()})
