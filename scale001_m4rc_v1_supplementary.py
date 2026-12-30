#!/usr/bin/env python3
"""SCALE001-M4-RC-V1 supplementary (post-run, descriptive; no gate is computed here):
gain attribution per comparison, D failures, off-table episodes per arm, and the G3 knock-off trace (who held control when a
block left the table). Run with the policy venv:  ../external/scale001/policy-venv/bin/python scale001_m4rc_v1_supplementary.py <out.json>"""
import json
import sys

import scale001_m4rc_v1_driver as V
import scale001_m4v1_analyze as AN


def main(dst):
    d = json.load(open("docs/scale001/m4rc/v1/rcv1_analysis.json"))
    ps, st = d["per_scene"], V.state()
    lab_of = {s: lab for lab, p in st["processes"].items() for s in p["scenes"]}
    eps = {}
    for lab in sorted(st["processes"]):
        for line in open(f"{AN.OUT}/{lab}/record/episodes.jsonl"):
            e = json.loads(line)
            eps[(e["plan"]["env_seed"], V.protocol_arm(e["plan"]))] = AN.episode(lab, e)
    inv = lambda r: [{k: i[k] for k in ("invocation", "start_step", "end_step", "end", "steps", "stacked_at_start", "detail")} for i in r.get("invocations", [])]  # noqa: E731
    out = {"gain_attribution": {}, "D_failures": [], "off_table_episodes": {}, "G3_knock_off_trace": []}
    for name, x, y in [("D_vs_B", "D", "B"), ("D_vs_A", "D", "A"), ("D_vs_C", "D", "C"), ("C_vs_B", "C", "B")]:
        rows = []
        for s, g in ps.items():
            if g[x]["success"] and not g[y]["success"]:
                r = eps[(int(s), x)]
                rows.append({"scene": int(s), "how": "capability_held_episode_end" if any(i["end"] == "episode_end" for i in r.get("invocations", [])) else "pi05_after_handoff",
                             "invocations": inv(r)})
        out["gain_attribution"][name] = rows
    for s, g in ps.items():
        if not g["D"]["success"]:
            r = eps[(int(s), "D")]
            out["D_failures"].append({"scene": int(s), "failure_class": r.get("failure_class"), "invocations": inv(r)})
    for (s, a), r in sorted(eps.items()):
        if r.get("final_off_table"):
            out["off_table_episodes"].setdefault(a, []).append(s)
            hdr, recs = AN._priv_rows(r["dir"])
            first = None
            for rr in recs:
                if "step" in rr and rr.get("objects"):
                    o = AN._objects_at([rr], hdr, int(rr["step"]))
                    if o and any(v[2] < AN.LB.OFF_TABLE_Z for v in o.values()):
                        first = {"step": int(rr["step"]), "blocks": [b for b, v in o.items() if v[2] < AN.LB.OFF_TABLE_Z]}
                        break
            held = [i for i in r.get("invocations", []) if first and i["start_step"] <= first["step"] <= i["end_step"] and i["steps"]]
            out["G3_knock_off_trace"].append({"scene": s, "arm": a, "B_off_table": eps[(s, "B")].get("final_off_table"), "first_off_table": first,
                                              "control_at_that_step": "capability" if held else "pi05", "invocations": inv(r)})
    json.dump(out, open(dst, "w"), indent=1)
    print(json.dumps({k: (len(v) if isinstance(v, list) else {a: len(x) for a, x in v.items()}) for k, v in out.items()}))


if __name__ == "__main__":
    main(sys.argv[1])
