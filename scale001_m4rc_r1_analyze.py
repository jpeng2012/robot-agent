#!/usr/bin/env python3
"""SCALE001-M4-RC-R1 readiness analysis (policy-venv; CPU; offline privileged labels for diagnosis only).
  policy-venv/bin/python scale001_m4rc_r1_analyze.py <out.json>
Reuses the RC-R0 per-episode analysis and ownership checks (scale001_m4rc_diag_analyze.checks) unchanged, and adds the
declared RC-R1 checks: C strictness (b3_on_b2 never becomes true during a v3s-held step; every v3s decision at b2-on-b1 /
b3-not-on-b2 is the contract abstention), restoration, safety, timeouts, and the matched rc_diag01 comparison."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_m1b2_labels as LB  # noqa: E402
import scale001_m4rc_diag_analyze as DA  # noqa: E402
import scale001_m4rc_r1_driver as R1  # noqa: E402
import scale001_m4rc_provenance as PV  # noqa: E402
import scale001_m4v1_analyze as AN  # noqa: E402

ABL = "top-block placement outside the restoration-only contract"
ERR = ("timeout_or_sandbox_error", "compute_budget", "step_budget", "step_error", "invalid_status", "rejected_action")


def b3_on_b2_steps(recs, hdr, s0, s1):
    out = []
    for r in recs:
        if "step" in r and r.get("objects") and s0 < int(r["step"]) <= s1:
            out.append((int(r["step"]), LB.relations("stack_blocks_three", r, hdr).get("b3_on_b2")))
    return out


def main(dst):
    plan = json.load(open(R1.PLAN))
    own_all = [json.loads(l) for l in open(f"{AN.OUT}/{R1.LABEL}/record/ownership.jsonl")]
    ref = {(r["scene"], r["ownership_mode"]): r for r in json.load(open(f"{R1.R}/docs/scale001/m4rc/diag_analysis.json"))["episodes"]}
    rows = []
    for k, line in enumerate(open(f"{AN.OUT}/{R1.LABEL}/record/episodes.jsonl")):
        e = json.loads(line)
        case = plan["cases"][e["episode"]]
        assert case["scene"] == e["plan"]["env_seed"], "plan order"
        row = AN.episode(R1.LABEL, e)
        src = PV.load_steps(f"{row['dir']}/steps.jsonl")
        own = [o for o in own_all if o["episode"] == e["episode"]]
        row.update(protocol_arm=case["protocol_arm"], implementation=case["implementation"], ownership_mode=e["plan"]["ownership"],
                   capability_path=e["plan"]["capability"], action_sources={s: sum(1 for v in src.values() if v == s) for s in set(src.values())})
        hdr, recs = AN._priv_rows(row["dir"])
        raw = e["capability"]["invocations"]
        for inv, r in zip(row.get("invocations", []), raw):
            inv["continuation"] = bool(r.get("continuation"))
            inv["trigger_step"] = r.get("trigger_step")
            inv["decisions"] = [{"status": d.get("status"), "evidence": (d.get("evidence") or "")[:110], "n_actions": d.get("n_actions")} for d in r.get("decisions", [])][:3]
            b3 = b3_on_b2_steps(recs, hdr, inv["start_step"], inv["end_step"])
            inv["b3_on_b2_became_true"] = any(v for _, v in b3) and not (b3 and b3[0][1] and all(v for _, v in b3))
            inv["b3_on_b2_at_end"] = b3[-1][1] if b3 else None
        row["checks"] = DA.checks(e, row, own, src)
        invs = row.get("invocations", [])
        if case["implementation"] == "v3s":
            row["C_strict"] = {
                "no_top_placement_offline": not any(i["b3_on_b2_became_true"] for i in invs),
                "abstentions_with_contract_reason": [i["invocation"] for i in invs if any(ABL in d["evidence"] for d in i["decisions"])],
                "contract_abstentions_returned_no_action": all(i["steps"] == 0 for i in invs if any(ABL in d["evidence"] for d in i["decisions"])),
                "restorations": [i["invocation"] for i in invs if i["stacked_at_start"] is False and i["stacked_at_end"] is True and i["end"] == "completed"]}
        row["safety"] = {"rejected_chunks": sum(1 for i in invs if i["end"] == "rejected_action"),
                         "commanded_min_z": min([i["tcp"]["commanded_min_z"] for i in invs if i.get("tcp") and i["tcp"]["commanded_min_z"] is not None], default=None),
                         "measured_min_z": min([i["tcp"]["measured_min_z"] for i in invs if i.get("tcp") and i["tcp"]["measured_min_z"] is not None], default=None),
                         "max_base_xy_move_m": max([i["base_xy_move_m"] for i in invs if i["base_xy_move_m"] is not None], default=None),
                         "any_block_off_table": any(i["any_block_off_table_at_end"] for i in invs), "max_compute_s": max([i["compute_s"] or 0 for i in invs], default=None)}
        row["provider_program_errors"] = [{"invocation": i["invocation"], "end": i["end"], "handed_back": True} for i in invs if i["end"] in ERR]
        m = ref.get((row["scene"], row["ownership_mode"])) if case["implementation"] == "v3" else None
        if m:
            row["matched_rc_diag01"] = {"success": m["success"], "steps": m["steps"], "first_chunk_sha256": m["first_chunk_sha256"],
                                        "identical_success_steps": (m["success"], m["steps"]) == (row["success"], row["steps"])}
        rows.append(row)
    chk = lambda r: (r["checks"]["external_from_vla_only"] and not r["checks"]["capability_openings_that_initiated"] and r["checks"]["invocations_le_2"]
                     and r["checks"]["every_invocation_has_end"] and r["checks"]["continuation_only_after_completed"]
                     and r["checks"]["no_vla_step_between_invocation_and_continuation"] and r["checks"]["handoff_next_action_is_vla"]
                     and r["closed_by"] in ("terminated", "truncated"))
    res = {"label": R1.LABEL, "plan_sha256": R1.sha(R1.PLAN), "episodes": rows,
           "ownership_checks_all_hold": all(chk(r) for r in rows),
           "C_strictness_valid": all(r["C_strict"]["no_top_placement_offline"] and r["C_strict"]["contract_abstentions_returned_no_action"] for r in rows if "C_strict" in r),
           "rejected_chunks": sum(r["safety"]["rejected_chunks"] for r in rows), "provider_program_errors": sum(len(r["provider_program_errors"]) for r in rows)}
    json.dump(res, open(dst, "w"), indent=1, default=str)
    for r in rows:
        print(r["scene"], r["protocol_arm"], r["implementation"], r["ownership_mode"], "success", r["success"], r["closed_by"], r["steps"], r["action_sources"])
        for i in r.get("invocations", []):
            print("   inv", i["invocation"], "cont" if i["continuation"] else "ext", i["start_step"], i["end_step"], i["end"], "steps", i["steps"], "b2", i["stacked_at_start"], "->", i["stacked_at_end"],
                  "b3_became", i["b3_on_b2_became_true"], "tcp", i.get("tcp"), "|", [d["evidence"][:70] for d in i["decisions"][:1]])
        print("   checks", {k: v for k, v in r["checks"].items() if k != "ownership_events"})
        print("   ownership", [(o["kind"], o["step"], o.get("why") or o.get("source") or o.get("after")) for o in r["checks"]["ownership_events"]])
        for k in ("C_strict", "safety", "matched_rc_diag01"):
            if k in r:
                print("  ", k, r[k])
    print({k: v for k, v in res.items() if k != "episodes"})


if __name__ == "__main__":
    main(sys.argv[1])
