#!/usr/bin/env python3
"""SCALE001-M4-RC-R0 V1 event-provenance audit (pure Python, CPU, reads the consumed V1 records only).
  python3 scale001_m4rc_v1_audit.py <out.json>"""
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_m4rc_provenance as PV  # noqa: E402

OUT = "/home/user/workspace/robot_policy/external/scale001/out/m4r1"
ARMS = {"A": "A", "R": "B", "F": "C"}


def main(dst, out=OUT, quiet=False):
    eps = {}
    for b in sorted(glob.glob(f"{out}/v1_b0*")):
        for line in open(f"{b}/record/episodes.jsonl"):
            e = json.loads(line)
            p = e["plan"]
            e["_dir"] = f"{b}/record/ep{e['episode']:02d}_seed{e['seed']}"
            eps[(p["env_seed"], p["policy_seed"], ARMS[p["arm"]])] = e
    pairs = sorted({k[:2] for k in eps})
    trig = collections.Counter()
    rows = []
    for s, ps in pairs:
        ok = {x: eps[(s, ps, x)]["success_signal_seen"] for x in "ABC"}
        rec = {"pair": f"{s}/{ps}", "success": ok, "arms": {}}
        for x in "ABC":
            e = eps[(s, ps, x)]
            src = PV.load_steps(f"{e['_dir']}/steps.jsonl")
            tr = PV.classify_triggers(e, src)
            for t in tr:
                trig[(x, t["release_source"], t["oracle"], t["acted"], t["not_acted_because"])] += 1
            invs = e.get("capability", {}).get("invocations", []) if x == "C" else []
            n_src = collections.Counter(src.values())
            cap_releases = [g["step"] for g in e["grip_events"] if g["to"] == "open" and src.get(g["step"]) == PV.CAPABILITY]
            succ_step = None
            if e["success_signal_seen"]:
                for line in open(f"{e['_dir']}/steps.jsonl"):
                    r = json.loads(line)
                    if r.get("is_success"):
                        succ_step = r["step"]
                        break
            rec["arms"][x] = {"triggers": tr, "action_sources": dict(n_src), "capability_releases": cap_releases, "first_success_step": succ_step,
                              "first_success_source": src.get(succ_step) if succ_step else None, "closed_by": e["closed_by"],
                              "invocations": [{k: i.get(k) for k in ("invocation", "release_step", "trigger_step", "start_step", "end_step", "end", "detail", "steps")} for i in invs]}
        rows.append(rec)
    # the nine C-vs-B gains: verify the claimed chain
    gains = [r for r in rows if r["success"]["C"] and not r["success"]["B"]]
    chain = []
    for r in gains:
        c = r["arms"]["C"]
        inv = c["invocations"]
        t2 = [t for t in c["triggers"] if t["acted"]]
        ch = {"pair": r["pair"],
              "inv1_restored": len(inv) >= 1 and inv[0]["end"] == "completed" and "verified" in (inv[0]["detail"] or "") and "not verified" not in (inv[0]["detail"] or ""),
              "inv2_release_by_capability": len(t2) >= 2 and t2[1]["release_source"] == PV.CAPABILITY,
              "inv2_release_inside_inv1": len(inv) >= 2 and inv[0]["start_step"] <= inv[1]["release_step"] <= inv[0]["end_step"],
              "inv2_oracle_intact": len(t2) >= 2 and t2[1]["oracle"] == "satisfied",
              "inv2_end": inv[1]["end"] if len(inv) >= 2 else None,
              "success_during_inv2": bool(len(inv) >= 2 and c["first_success_step"] and inv[1]["start_step"] <= c["first_success_step"] <= inv[1]["end_step"]),
              "success_step_source": c["first_success_source"]}
        ch["chain_holds"] = all(ch[k] for k in ("inv1_restored", "inv2_release_by_capability", "inv2_release_inside_inv1", "inv2_oracle_intact", "success_during_inv2")) and ch["inv2_end"] == "episode_end"
        chain.append(ch)
    def acting(r, t):                                       # P6 numerator: the invocation started at this trigger returned actions
        return any(i["trigger_step"] == t["trigger_step"] and (i["steps"] or 0) > 0 for i in r["arms"]["C"]["invocations"])
    intact_given = [(r["pair"], t) for r in rows for t in r["arms"]["C"]["triggers"] if t["acted"] and t["oracle"] == "satisfied"]
    intact_acted = [(p, t) for p, t in intact_given if acting(next(r for r in rows if r["pair"] == p), t)]
    intact_acted_cap = [(p, t) for p, t in intact_acted if t["release_source"] == PV.CAPABILITY]
    # retrospective replay of the proposed ownership rules over C's recorded trigger sequence (consumed evidence)
    counter = collections.Counter()
    for r in rows:
        c = r["arms"]["C"]
        o = PV.Ownership("restore_only")
        for t in c["triggers"]:
            if t["acted"] or t["not_acted_because"] is None:
                o.on_trigger(t["trigger_step"], t["release_source"])
                if o.state == PV.ACTIVE:
                    o.on_invocation_end(t["trigger_step"], "completed", 0)
        counter["external_initiations_under_new_rule"] += o.n_external
        counter["capability_release_triggers_refused"] += sum(e["kind"] == "trigger_refused" and e["release_source"] == PV.CAPABILITY for e in o.events)
    res = {"pairs": len(rows),
           "trigger_table": [{"arm": k[0], "release_source": k[1], "oracle": k[2], "acted": k[3], "not_acted_because": k[4], "n": v} for k, v in sorted(trig.items(), key=str)],
           "gains_C_vs_B": [r["pair"] for r in gains], "gain_chain": chain, "all_gain_chains_hold": all(c["chain_holds"] for c in chain),
           "intact_triggers_given_to_C": len(intact_given), "intact_triggers_given_from_capability_release": sum(t["release_source"] == PV.CAPABILITY for _, t in intact_given),
           "intact_trigger_actions": [p for p, _ in intact_acted], "intact_trigger_actions_from_capability_release": [p for p, _ in intact_acted_cap],
           "intact_actions_equal_gains": sorted(p for p, _ in intact_acted) == sorted(r["pair"] for r in gains),
           "losses_C_vs_A": [{"pair": r["pair"], "success": r["success"], "C_invocations": r["arms"]["C"]["invocations"], "B_triggers": r["arms"]["B"]["triggers"]}
                             for r in rows if r["success"]["A"] and not r["success"]["C"]],
           "retrospective_ownership_rule": dict(counter), "rows": rows}
    open(dst, "w").write(json.dumps(res, indent=1))
    if quiet:
        return res
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "losses_C_vs_A")}, indent=1)[:6000])
    for l in res["losses_C_vs_A"]:
        print("LOSS", l["pair"], l["success"], [(i["trigger_step"], i["end"], (i["detail"] or "")[:50]) for i in l["C_invocations"]], [(t["trigger_step"], t["release_source"], t["oracle"], t["acted"]) for t in l["B_triggers"]])


if __name__ == "__main__":
    main(sys.argv[1])
