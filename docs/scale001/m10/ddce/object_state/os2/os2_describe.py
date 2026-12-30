# OS2 descriptive supplement (after the frozen scoring; no gate, nothing re-scored). Trusted side.
#   python3 os2_describe.py <results.json> <out.json>
import json, glob, sys
R = "../external/scale001/out/m4r1/os2_look1"
res = json.load(open(sys.argv[1])); out = []
for r in res["rows"]:
    f = glob.glob(f"{R}/privileged/priv_open_microwave_seed{r['seed']}_ep*.jsonl")[0]
    d = {}
    for l in open(f):
        j = json.loads(l)
        if "step" in j: d[j["step"]] = j["articulations"]["044_microwave"]["qpos"][0]
    last = max(d); row = {"situation": r["situation"], "seed": r["seed"], "steps": r["steps"], "official_success": r["success"], "eligible": r["eligible"],
                          "angle_max": round(max(d.values()), 4), "angle_end": round(d[last], 4)}
    if r["eligible"]:
        pre = [d[s] for s in range(500, 601)]; p2 = r["call"]["end"]
        row.update(angle_range_500_600=round(max(pre) - min(pre), 4), angle_at_look=r["angle"]["before"], angle_at_handback=r["angle"]["after_withdrawal"],
                   first_step_door_moved_after_handback=next((s for s in range(p2 + 1, last + 1) if abs(d[s] - d[p2]) > 0.05), None))
    out.append(row)
json.dump(out, open(sys.argv[2], "w"), indent=1)
for o in out: print(o)
