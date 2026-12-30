"""ATT2-P2b-D2: CPU-only analyses of the archived evidence that the D2 pilot design depends on (exploratory).

  1. Replay sufficiency: what the archive holds for reconstructing a refusal snapshot, and how two autonomous reruns
     of the same episode under identical code compare (development T vs Stage 0 attempt 4 T, one fresh process per
     episode; attempt 4 T vs U1).
  2. The terminal refusals for which a nominal replan exists, and why the deployed loop did not try it.
  3. Whether every C2-available terminal refusal is also C3-available (archived P_relax).
  4. C3 under the eligible revision only (d2_margin_audit: BODY_GAP_M and CHAIN_MARGIN_RAD): whether the refused move
     becomes feasible on the decision estimate, from the archived per-candidate slack (certain / possible / no).
  5. Goal predicates at S on the archived true poses (the deployed harness predicate).
Writes d2_offline.json."""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d1_inventory as I  # noqa: E402
import d2_margin_audit as MA  # noqa: E402
import d2_outcome as O  # noqa: E402

P, S, ARMS = I.P, I.S, I.ARMS
P2 = HERE.parent / "p2"
DEV, A4 = P2 / "development" / "evidence", P2 / "stage0_attempt4"
JOINT_DELTA = float(S.DEFS["delta"]["joint_margin_rad"])


def rows(pattern):
    out = {}
    for f in sorted(glob.glob(str(pattern))):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


def coarse(ep):
    return (ep["end"], len(ep["moves"]), [(x["after_moves"], x["object"]) for x in ep["refusals"]], ep["replans"])


def first_diff(a, b):
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return k if k is not None or len(a) == len(b) else min(len(a), len(b))


def replay_sufficiency():
    dev, t4, u4 = rows(DEV / "w*_T.jsonl"), rows(A4 / "w*_T.jsonl"), rows(A4 / "w*_U1.jsonl")
    sample = next(iter(dev.values()))
    pairs = []
    for k in sorted(t4):
        a, d = t4[k], dev[k]
        ha = [t["privileged"]["snapshot_hash"] for t in a["traces"]]
        hd = [t["privileged"]["snapshot_hash"] for t in d["traces"]]
        pairs.append({"key": k, "steps": [len(a["deployed_digests"]), len(d["deployed_digests"])],
                      "first_differing_step": first_diff(a["deployed_digests"], d["deployed_digests"]),
                      "snapshots": [len(ha), len(hd)], "snapshot_hash_equal": sum(x == y for x, y in zip(ha, hd)),
                      "coarse_equal": coarse(a["episode"]) == coarse(d["episode"])})
    tu = [{"key": k, "coarse_equal": coarse(t4[k]["episode"]) == coarse(u4[k]["episode"])} for k in sorted(t4) if k in u4]
    with_s = [p for p in pairs if p["snapshots"][0] and p["snapshots"][1]]
    return {
        "archived_row_fields": sorted(sample),
        "actions_archived": any(k in sample for k in ("actions", "deployed_actions")),
        "per_step_digests_archived": "deployed_digests" in sample,
        "snapshot_restorable_from_archive": False,
        "why_not_restorable": "S is an in-memory object graph plus physics and generators (att2p2_state); only its hash, "
                              "truth_at_S and contacts_at_S are archived. No action history is archived, and a physics-only "
                              "replay would not rebuild the observer, planner and controller objects that S includes.",
        "dev_vs_a4T": {"episodes": len(pairs), "digest_identical": sum(p["first_differing_step"] is None for p in pairs),
                       "first_differing_steps": sorted(p["first_differing_step"] for p in pairs if p["first_differing_step"] is not None),
                       "refusal_snapshots_compared": sum(min(p["snapshots"]) for p in with_s),
                       "snapshot_hash_equal": sum(p["snapshot_hash_equal"] for p in with_s),
                       "coarse_outcome_equal": sum(p["coarse_equal"] for p in pairs), "detail": pairs},
        "a4T_vs_a4U1": {"episodes": len(tu), "coarse_outcome_equal": sum(x["coarse_equal"] for x in tu),
                        "detail": tu, "note": "U1 ran 11 episodes in one process; T one process per episode (attempt-4 §5: none identical step for step)"},
        "conclusion": "Exact reconstruction of the archived snapshots is impossible: no actions are archived, and autonomous reruns "
                      "under native rendering diverge step for step (renderer history; D0) even with identical code, seeds and one "
                      "fresh process per episode. The coarse refusal point (end, moves, refused object, replans) recurred in every "
                      "development vs attempt-4 pair. The pilot therefore branches from fresh in-process captures.",
    }


def nominal_replan_terminal(recs, traces):
    out = []
    for r in recs:
        if r["terminal"] and r["C1"] == "available":
            t = traces[(r["key"], r["caller"])]
            rt = P.runtime_view(t)
            out.append({"key": r["key"], "caller": r["caller"], "moves_before": t["moves_before"], "object": rt["e0"]["object"],
                        "moves_left": rt["e0"]["moves_left"], "nominal_replan": rt["p_same"]["replan"]["signature"],
                        "why_not_tried": "caller 'terminal': the episode's one replan (MAX_REPLANS = 1) was used at an earlier refusal, "
                                         "so _replan returned None without planning; the nominal replan on the decision estimate selects"})
    callers = Counter(r["caller"] for r in recs if r["terminal"])
    return {"terminal_callers": dict(callers), "terminal_with_nominal_replan": out,
            "terminal_caller_only": [r["key"] for r in recs if r["terminal"] and r["caller"] == "terminal"],
            "terminal_caller_only_with_c1": sum(1 for r in recs if r["terminal"] and r["caller"] == "terminal" and r["C1"] == "available")}


def eligible_c3_bound(rt, tau):
    """Refused move on the decision estimate under the eligible revision only (BODY_GAP_M - tau if clearance blocks,
    CHAIN_MARGIN_RAD - delta if the joint margin blocks; FINGER_REACH_M, HAND_HALF_M, MIN_TRANSPORT_M unchanged).
    The archived slack gives, per candidate and side, the worst part (body or hand) only, so a body-bound side that
    the gap change clears may still be hand-bound: 'possible'."""
    e0 = rt["e0"]
    blocking = e0["sensitivity"].get("blocking") or []
    names = sorted({n for b in blocking for n in S.DEFS["delta"]["bound_names"].get(b, [])})
    gap = tau if "clearance" in names else 0.0
    jd = JOINT_DELTA if "joint_margin" in names else 0.0
    revision = {k: v for k, v in (("BODY_GAP_M", -gap), ("CHAIN_MARGIN_RAD", -jd)) if v}
    sl = e0["slack"]
    if sl["carry_m"] < 0:
        return {"refused_move": "no", "why": "carry below MIN_TRANSPORT_M (not eligible)", "revision": revision, "blocking": blocking}
    best = "no"
    for c in sl["candidates"]:
        if c.get("joint_rad", 0.0) + jd < 0:
            continue
        sides = []
        for s, by in ((c["grasp_m"], c["grasp_by"]), (c["place_m"], c["place_by"])):
            if s >= 0:
                sides.append("yes")
            elif by[1] == "body" and s + gap >= 0:
                sides.append("possible")
            else:
                sides.append("no")
        v = "no" if "no" in sides else ("possible" if "possible" in sides else "yes")
        best = max(best, v, key=("no", "possible", "yes").index)
    return {"refused_move": best, "revision": revision, "blocking": blocking}


def run():
    inv = I.run()
    recs = inv["refusals"]
    el = sorted((t for t in P.load() if S.eligible(t)), key=lambda t: (t["key"], t["caller"]))
    traces = {(t["key"], t["caller"]): t for t in el}
    import att2p2_run as RUN
    eps, keys, _ = RUN.episodes()
    task = {k: e["task"] for k, e in zip(keys, eps)}
    per = []
    for r in recs:
        t = traces[(r["key"], r["caller"])]
        rt, tau = P.runtime_view(t), S.tau_of(t)
        g = O.goals(task[r["key"]], t["privileged"]["truth_at_S"])
        per.append({"key": r["key"], "caller": r["caller"], "terminal": r["terminal"], "level": r["level"],
                    "archived_C3": r["C3"], "eligible_C3": eligible_c3_bound(rt, tau),
                    "goals_at_S": g, "progress_at_S": sum(g) / len(g)})
    term = [x for x in per if x["terminal"]]
    c2_term = [r for r in recs if r["terminal"] and r["C2"] != "none"]
    panel = {p["key"]: p for p in inv["panel"]}
    out = {
        "schema": "att2.p2b.d2.offline.v1", "exploratory": True,
        "replay": replay_sufficiency(),
        "nominal_replan": nominal_replan_terminal(recs, traces),
        "c2_terminal_also_c3_archived": {"c2_available_terminal": len(c2_term), "also_c3_archived": sum(r["C3"] != "none" for r in c2_term),
                                         "keys": [r["key"] for r in c2_term],
                                         "note": "archived P_relax also lowered FINGER_REACH_M, HAND_HALF_M and (carry) MIN_TRANSPORT_M, which are not eligible"},
        "eligible_c3_refused_move": {
            "terminal": dict(Counter(x["eligible_C3"]["refused_move"] for x in term)),
            "terminal_archived_c3_available": dict(Counter(x["eligible_C3"]["refused_move"] for x in term if x["archived_C3"] != "none")),
            "all": dict(Counter(x["eligible_C3"]["refused_move"] for x in per)),
            "terminal_no_eligible_revision": sum(1 for x in term if not x["eligible_C3"]["revision"]),
            "c2_terminal": {k: next(x["eligible_C3"]["refused_move"] for x in per if x["key"] == k and x["terminal"]) for k in [r["key"] for r in c2_term]},
            "note": "the refused move only; a C3 plan may start with another object, so plan availability is decided by the planner at S in the pilot"},
        "goals_at_S": {"terminal_progress_at_S": dict(Counter(round(x["progress_at_S"], 3) for x in term)),
                       "terminal_any_goal_at_S": sum(any(x["goals_at_S"]) for x in term), "terminal": len(term)},
        "panel": [{"key": k, "cell": panel[k]["cell"][:3].strip(), "caller": panel[k]["caller"], "terminal": panel[k]["terminal"],
                   "archived": {b: panel[k][b] for b in ("C1", "C2", "C3")},
                   "eligible_C3": next(x["eligible_C3"] for x in per if x["key"] == k and x["caller"] == panel[k]["caller"]),
                   "goals_at_S": next(x["goals_at_S"] for x in per if x["key"] == k and x["caller"] == panel[k]["caller"])}
                  for k in panel],
        "refusals": per,
    }
    return out


if __name__ == "__main__":
    res = run()
    (HERE / "d2_offline.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("refusals", "panel", "replay")}, indent=1, default=str)[:4000])
    rp = res["replay"]
    print(json.dumps({k: v for k, v in rp.items() if k not in ("archived_row_fields",)} | {"dev_vs_a4T": {k: v for k, v in rp["dev_vs_a4T"].items() if k != "detail"}}, indent=1, default=str)[:2500])
    for p in res["panel"]:
        print(p["cell"], p["key"], p["caller"], p["archived"], p["eligible_C3"]["refused_move"], p["eligible_C3"]["revision"], p["goals_at_S"])
