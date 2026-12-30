#!/usr/bin/env python3
"""SCALE001-M3-P2 reserve scenes (frozen reserve rule of docs/scale001/p2/frozen_p2.json + amendment A1).
Adequacy failed on LABELS ALONE (no provider has run on dev or confirmation): tipped_recall needs >= 3 scenes and >= 20
visible tipped items; dev had 5 items in 2 scenes, confirmation 2 items in 0 visible-tipped scenes. Per the frozen rule
the next unused hanging_mug seeds of the slot (C_tipped_air, any stratum) are added in rank order, 3 per partition (the
frozen maximum). Amendment A1 (recording only): the 20-keyframe cap at cadence 300 ended these scenes while the arm still
occluded the tipped mug, so reserve scenes use cadence 600, dwell 10 keyframes, cap 22 (disk ceiling).

  python3 scale001_p2_reserve.py      -> docs/scale001/p2/plans/{dev,confirmation}_reserve.json"""
import json

import scale001_p2_declare as DEC

PROBE = DEC.EXT


def main():
    model_of = {}
    for f in ("probe_hm_a", "probe_hm_b"):
        for l in open(PROBE / f / "probe.jsonl"):
            r = json.loads(l)
            model_of[r["seed"]] = r["mug_model_id"]
    plans = DEC.assign(model_of)
    used = set(DEC.PILOT["hanging_mug"]) | {e["seed"] for eps in plans.values() for e in eps if e["task"] == "hanging_mug"}
    free = [s for s in DEC.rank("hanging_mug", DEC.POOL) if s not in used]
    for i, part in enumerate(("dev", "confirmation")):
        eps = [{"task": "hanging_mug", "seed": s, "scenario": "C_tipped_air", **{**DEC.KIND["C_tipped_air"], "dwell_kf": 10}, "partition": f"p2_{part}", "distribution": "challenge",
                "slot_stratum": None, "stratum_eval_only": DEC.stratum(model_of[s]), "reserve": "A1"} for s in free[3 * i:3 * i + 3]]
        p = {"purpose": f"SCALE001-M3-P2 {part} reserve scenes for tipped adequacy (frozen reserve rule + amendment A1)", "cadence_physics_steps": 600, "max_keyframes": 22, "episodes": eps}
        (DEC.D / "plans" / f"{part}_reserve.json").write_text(json.dumps(p, indent=1))
        print(part, [(e["seed"], e["stratum_eval_only"]) for e in eps])


if __name__ == "__main__":
    main()
