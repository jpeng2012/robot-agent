"""ATT4-P2A results (CPU, after the run; reads out/att4_p2a, writes p2_results.json). Diagnostic only: truth is used here and nowhere in the run.

Per move of HF and PA: the clearance the check predicted, the clearance the live guard saw (hand boxes against ESTIMATED neighbours), and the real
one (the simulator's hand hulls and the held object against the TRUE neighbours along the recorded path); planned against dispatched grasp."""
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p1"), str(HERE.parent / "hand_model")]
import numpy as np  # noqa: E402
import p1_handpaths as HP  # noqa: E402
import p2_bench as B  # noqa: E402

ARMS = ("C0", "C1", "C2", "B1", "B3", "B13", "K_HS", "K_HX", "HF", "PA")


def rows():
    return {j["case"]: json.loads((B.OUT / f"roundfinal/w{j['job']:02d}_P1A.jsonl").read_text()) for j in B.jobs()}


def low(d):
    return min(((v, p) for p, v in d.items()), default=(None, None))


def neighbours(z, idx, st):
    i = int(z["active"][idx[0]])
    return [(n, st["half_size_m"][n], z["object_pos"][idx[0], j], z["object_mat"][idx[0], j].reshape(3, 3)) for j, n in enumerate(st["objects"]) if j != i]


def path_moves(real):
    """{(worker, arm, repeat): [one dict per pick-and-place]} for every arm; the episode and its replay are left out."""
    out, around = {}, {}
    for (tag, label), z, st in HP.runs(B.OUT / "paths"):
        x = label.split("|")
        if x[1] == "episode":
            continue
        for idx in HP.moves(z):
            if not (z["skill"][idx] == "reach_to_grasp").any():         # contract A's few preshape and reopen steps: hand clearance only, in `finger_steps`
                around.setdefault((tag, x[1], int(x[2])), []).append(low(HP.measure(real, z, idx, np.array(["release"] * len(idx)), st, neighbours(z, idx, st))["real"])[0])
                continue
            ph, i = HP.phases(z, idx), int(z["active"][idx[0]])
            others = neighbours(z, idx, st)
            m, rng = HP.measure(real, z, idx, ph, st, others), np.array(st["joint_range"])
            full = HP.measure(real, z, idx, ph, st, others, full=True)["real"] if x[1] == "PA" else None
            out.setdefault((tag, x[1], int(x[2])), []).append({
                "object": st["objects"][i], "real_hand_mm": low(m["real"]), "real_object_mm": low(m["object"]), "real_by_phase_mm": m["real"], "deployed_rectangle_mm": m["deployed"],
                "same_path_hand_fully_open_mm": full and low(full), "contacts_with_others": HP.contacts(z, idx, st), "finger_max_m": round(float(np.abs(z["qpos_finger"][idx]).max()), 5),
                "joint_margin_rad": round(float(np.minimum(z["qpos_arm"][idx] - rng[:, 0], rng[:, 1] - z["qpos_arm"][idx]).min()), 3)})
    return out, around


def main():
    real, R, out = HP.Paths(), rows(), {"schema": "att4.p2a.results.v1", "run": json.loads((B.OUT / "RUN.json").read_text()), "cases": {}}
    P, around = path_moves(real)
    for j in B.jobs():
        r, tag = R[j["case"]], f"w{j['job']:02d}"
        runs, s = r["branches"]["refusal"]["runs"], json.loads((B.OUT / f"safety_{tag}.json").read_text())[0]
        c = {"key": j["key"], "steps": r["steps"], "watch": {k: s[k] for k in ("steps", "checked", "complete", "unseen", "task_events")}, "violations": len(s["violations"]), "start": s["starts"],
             "replay": [{"window": t["gates"]["source_replay"]["window"], "ok": t["gates"]["source_replay"]["ok"], "steps": [x["steps"] for x in t["gates"]["source_replay"]["replays"]], "restored": t["gates"]["deferred"]["passed"], "identical": t["gates"]["tt_p"]["identical"]} for t in r["traces"]],
             "goals_S": sum(r["branches"]["goals_S"]), "goals_end": {a: [sum(runs[a][k]["goals_end"]) for k in "123"] for a in ARMS}, "steps_used": {a: [runs[a][k]["steps"] for k in "123"] for a in ("HF", "PA")},
             "start_state_equal": all(x["start_digest_equal"] for a in runs.values() for x in a.values()), "reading": B.reading(runs, j["case"]), "moves": []}
        for a in ("HF", "PA"):
            for k in "123":
                x, geo = runs[a][k], P.get((tag, a, int(k)), [])
                plan, done = (x["decision"]["plan"]["steps"] or []), x["decision"].get("dispatched") or []
                assert len(plan) == len(done) == len(geo) == len(x["moves"]), (j["case"], a, k, len(plan), len(done), len(geo))
                for p, d, g, mv, ap in zip(plan, done, geo, x["moves"], x["apertures"]):
                    new = [v for v in x["decision"]["new_check"] if v["object"] == d["object"]]
                    pred = lambda v: min(q[0] for q in v["clearance_mm"].values()) if "clearance_mm" in v else min(v["real_mm"].values())          # noqa: E731
                    c["moves"].append({"arm": a, "repeat": int(k), "contract": d["contract"], "planned": p["candidate"], "dispatched": d["candidate"], "same_grasp": p["candidate"] == d["candidate"],
                                       "predicted_at_plan_mm": pred(new[0]) if new and d["contract"] != "deployed" else None,
                                       "predicted_at_dispatch_mm": min(v[0] for v in ap["at_dispatch_mm"].values()) if ap and ap.get("at_dispatch_mm") else pred(new[-1]) if new and d["contract"] != "deployed" else None,
                                       "live_guard_lowest_mm": ap["lowest_mm"] if ap and "lowest_mm" in ap else None, "width_m": (ap or {}).get("w_m"),
                                       "placed_off_by_mm": round(1000 * mv["xy_err_m"], 1), "complete": mv["complete"], "stop": mv["stop"], **g})
        out["cases"][j["case"]] = c
    every = [(k, g) for k, v in P.items() for g in v]
    out["all_arms"] = {"moves": len(every), "real_overlap": sum(min(g["real_hand_mm"][0], g["real_object_mm"][0] if g["real_object_mm"][0] is not None else 1e9) < 0 for _, g in every),
                       "touching_another_object": sum(bool(g["contacts_with_others"]) for _, g in every), "lowest_real_mm": min(g["real_hand_mm"][0] for _, g in every),
                       "contract_A_finger_steps_lowest_mm": min(min(v) for v in around.values())}
    out["observation"] = {k: {q: v[q] for q in ("object", "position_error_mm", "size_error_mm", "table")} for k, v in json.loads((HERE / "p2_cases_run.json").read_text()).items()}
    (HERE / "p2_results.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for n, c in out["cases"].items():
        print(n, c["goals_S"], c["goals_end"], c["steps_used"], c["watch"], c["violations"], c["start_state_equal"], c["reading"]["representation_claim"])
        for m in c["moves"]:
            print("   ", {k: v for k, v in m.items() if k not in ("real_by_phase_mm",)})
    print(out["all_arms"])


if __name__ == "__main__":
    main()
