#!/usr/bin/env python3
"""SCALE001-M4-RC-R0 diagnostic analysis (policy-venv; CPU; offline privileged labels for diagnosis only).
  policy-venv/bin/python scale001_m4rc_diag_analyze.py <label> <out.json>
Per episode: outcome, invocations (offline stack state, base move, commanded / measured TCP), ownership events, and
the declared engineering checks of docs/scale001/m4rc/diagnostic_plan.json."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_m4v1_analyze as AN  # noqa: E402
import scale001_m4rc_provenance as PV  # noqa: E402


def checks(e, row, own, src):
    invs = e["capability"]["invocations"]
    acted_trig = [t for t in e["trigger_candidates"] if t["acted"]]
    cap_open = [g["step"] for g in e["grip_events"] if g["to"] == "open" and src.get(g["step"]) == PV.CAPABILITY]
    c = {"external_initiations": len(acted_trig),
         "external_from_vla_only": all(PV.external_eligible(src.get(t["release_step"], "unknown")) for t in acted_trig),
         "capability_openings": cap_open,
         "capability_openings_that_initiated": [t["trigger_step"] for t in acted_trig if src.get(t["release_step"]) == PV.CAPABILITY],
         "invocations": len(invs), "continuations": sum(1 for i in invs if i.get("continuation")),
         "invocations_le_2": len(invs) <= 2, "every_invocation_has_end": all(i.get("end") for i in invs)}
    cont_ok, contiguous, handoff_ok = True, True, True
    for k, i in enumerate(invs):
        if i.get("continuation"):
            prev = invs[k - 1] if k else None
            cont_ok &= bool(prev and prev["end"] == "completed")
            if prev:
                contiguous &= prev["end_step"] == i["start_step"]          # no environment step (hence no VLA action) in between
    for i in invs:
        nxt = (i.get("end_step") or i["start_step"]) + 1
        later_cont = any(j.get("continuation") and j["start_step"] == i.get("end_step") for j in invs)
        if i["end"] != "episode_end" and not later_cont and nxt in src:
            handoff_ok &= src[nxt] in PV.VLA_SOURCES
    c.update(continuation_only_after_completed=cont_ok, no_vla_step_between_invocation_and_continuation=contiguous, handoff_next_action_is_vla=handoff_ok,
             ownership_events=[{k: v for k, v in o.items() if k not in ("episode", "seed")} for o in own])
    return c


def main(label, dst):
    rows = []
    own_all = [json.loads(l) for l in open(f"{AN.OUT}/{label}/record/ownership.jsonl")] if os.path.exists(f"{AN.OUT}/{label}/record/ownership.jsonl") else []
    for line in open(f"{AN.OUT}/{label}/record/episodes.jsonl"):
        e = json.loads(line)
        row = AN.episode(label, e)
        row["ownership_mode"] = e["plan"].get("ownership")
        row["replay_until"] = (e["plan"].get("replay") or {}).get("until")
        src = PV.load_steps(f"{row['dir']}/steps.jsonl")
        row["action_sources"] = {s: sum(1 for v in src.values() if v == s) for s in set(src.values())}
        for inv, raw in zip(row.get("invocations", []), e["capability"]["invocations"]):
            inv["continuation"] = bool(raw.get("continuation"))
            inv["trigger_step"] = raw.get("trigger_step")
            inv["evidence"] = [d.get("evidence", "")[:90] for d in raw.get("decisions", [])][:2]
        if e["plan"]["arm"] == "F":
            row["checks"] = checks(e, row, [o for o in own_all if o["episode"] == e["episode"]], src)
        rows.append(row)
    res = {"label": label, "episodes": rows,
           "engineering_all_hold": all(r["checks"]["external_from_vla_only"] and not r["checks"]["capability_openings_that_initiated"] and r["checks"]["invocations_le_2"]
                                       and r["checks"]["every_invocation_has_end"] and r["checks"]["continuation_only_after_completed"]
                                       and r["checks"]["no_vla_step_between_invocation_and_continuation"] and r["checks"]["handoff_next_action_is_vla"]
                                       and r["closed_by"] in ("terminated", "truncated") for r in rows if "checks" in r)}
    json.dump(res, open(dst, "w"), indent=1, default=str)
    for r in rows:
        print(r["scene"], r["arm"], r["ownership_mode"], "success", r["success"], r["closed_by"], r["steps"], "sources", r["action_sources"])
        for i in r.get("invocations", []):
            print("   inv", i["invocation"], "cont" if i["continuation"] else "ext", i["start_step"], i["end_step"], i["end"], "steps", i["steps"], "compute", i["compute_s"],
                  "stacked", i["stacked_at_start"], "->", i["stacked_at_end"], "base", i["base_xy_move_m"], "tcp", i.get("tcp"), "|", i["evidence"][:1], "|", (i["detail"] or "")[:60])
        if "checks" in r:
            print("   checks", {k: v for k, v in r["checks"].items() if k != "ownership_events"})
            print("   ownership", [(o["kind"], o["step"], o.get("why") or o.get("source") or o.get("after")) for o in r["checks"]["ownership_events"]])
    print("ENGINEERING_ALL_HOLD", res["engineering_all_hold"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
