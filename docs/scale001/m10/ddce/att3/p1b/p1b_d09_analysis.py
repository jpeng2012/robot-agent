"""ATT3-P1b-D09 offline analysis (CPU; designer-only; reads simulator truth for diagnosis only; never agent-facing).

  python p1b_d09_analysis.py [EVIDENCE_DIR]      print the summary and write p1b_d09_results.json

Records of D09's refusal: P1a's archive, the two ATT3-P1b-REP captures, the export rows of Q0 attempts 2 and 3, and
the ten captures of this diagnostic (p1b_d09.py). Per record: the estimate and, where a truth sidecar exists, the true
poses at the refusal, the estimate's error, the margins, the decision identity, the class under the frozen p1b_equiv
criterion, the opportunity category (p1b_opportunity.classify, deployed clearance code) and the library decisions
recomputed at the capture. Across the ten captures: where two captures first differ, by level (physical state,
policy request, policy output).

Nothing here tunes a threshold."""
import gzip
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
for _p in (HERE.parent / "p1a", HERE, ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import p1b_d09 as D  # noqa: E402
import p1b_equiv as EQ  # noqa: E402
import p1b_rep_analysis as RA  # noqa: E402

EVIDENCE = HERE / "d09_evidence"
RESULTS = HERE / "p1b_d09_results.json"
wrap = RA.wrap
_OPP = {}


def _jsonl(f):
    return [json.loads(x) for x in Path(f).read_text().splitlines() if x.strip()]


def records(evidence=EVIDENCE):
    """[{"label", "source", "runtime", "episode", "library", "diag"}] in time order (a missing record is left out and
    listed by `missing`)."""
    import p1b_gap_analysis as GA
    key = D.case_entry()["key"]
    out, missing = [], []
    a = GA.rows()[key]
    out.append({"label": "archive", "source": "P1a attempt 2 archive", "runtime": a["branches"]["refusal"]["runtime"], "episode": a["episode"],
                "library": None, "diag": None})
    rep = RA.load(out_dir=HERE / "rep_evidence")[D.CASE]
    for lab in ("A", "B"):
        out.append({"label": f"rep_{lab}", "source": f"ATT3-P1b-REP capture {lab}", "runtime": rep[lab]["runtime"], "episode": rep[lab]["episode"],
                    "library": None, "diag": rep[lab]["diag"]})
    for lab, d in (("q0_att2", "run2_export_stopped"), ("q0_att3", "run3_export_stopped")):
        rows = [r for f in sorted((HERE / "q0_evidence" / d / "roundq0e").glob("w*_P1A.jsonl")) for r in _jsonl(f) if r.get("key") == key]
        for r in rows:
            out.append({"label": lab, "source": f"Q0 export ({d})", "runtime": r["branches"]["export"]["runtime"], "episode": r["episode"],
                        "library": r["branches"]["export"].get("library"), "diag": None})
    for rnd in D.ROUNDS:
        st = Path(evidence) / f"round{rnd}"
        rows = _jsonl(st / "w00_P1A.jsonl") if (st / "w00_P1A.jsonl").exists() else []
        side = st / "w00_DIAG.json.gz"
        diag = json.loads(gzip.open(side, "rt").read()) if side.exists() else None
        exp = ((rows[0].get("branches") or {}).get("export") or {}) if rows else {}
        if not exp.get("runtime"):
            missing.append({"label": rnd, "row": bool(rows), "safety_stop": rows[0].get("safety_stop") if rows else None,
                            "capture": (rows[0].get("branches") or {}).get("capture") if rows else None})
            continue
        out.append({"label": rnd, "source": "ATT3-P1b-D09", "runtime": exp["runtime"], "episode": rows[0]["episode"], "library": exp.get("library"),
                    "diag": diag, "seconds": rows[0].get("seconds"), "safety_stop": rows[0].get("safety_stop")})
    return out, missing


def name_map(e0, truth):
    """Estimate index -> true object name, by nearest true position (diagnosis only)."""
    names = {}
    for i, s in enumerate(e0["st"]):
        names[i] = min(truth, key=lambda o: math.hypot(truth[o][0] - s[0], truth[o][1] - s[1]))
    return names


def per_record(rec, arch):
    e0 = rec["runtime"]["e0"]
    sens, slack = e0.get("sensitivity") or {}, e0.get("slack") or {}
    cb = sens.get("clearance_binding") or {}
    v = EQ.classify(arch, {"e0": e0, "episode": rec["episode"]})
    out = {"label": rec["label"], "source": rec["source"],
           "estimate": [list(s[:3]) for s in e0["st"]], "obstacles": e0.get("obstacles"),
           "refused_object": e0.get("object"), "target": e0.get("target"),
           "margin_m": slack.get("geometry_m"), "feasible": slack.get("feasible"), "tau_m": e0.get("tau_m"),
           "binding": {k: cb.get(k) for k in ("candidate", "neighbour", "phase", "part")}, "blocking": sorted(sens.get("blocking") or []),
           # the capture's tied candidates as the criterion reports them (the tie rule itself is never called from here)
           "tied_candidates": next((x for k2, x in (v.get("binding") or {}).items() if k2.endswith("_capture") and isinstance(x, list)), None),
           "candidates": {c["id"]: {k: c.get(k) for k in ("grasp_m", "grasp_by", "place_m", "place_by", "joint_rad")} for c in slack.get("candidates") or []},
           "replan": {k: (e0.get("deployed_replan") or {}).get(k) for k in ("action", "reason")},
           "moves_left": e0.get("moves_left"), "steps_spent": e0.get("steps_spent"), "look_index": e0.get("look_index"),
           "moves": [[m.get("object"), m.get("candidate"), m.get("complete"), m.get("grasped")] for m in rec["episode"].get("moves") or []],
           "plan_actions": [p.get("action") for p in rec["episode"].get("plans") or []],
           "class_vs_archive": v["class"], "why": v["why"], "beyond_envelope": v["beyond_envelope"], "identity_differs": v["identity_differs"],
           "binding_relation": (v.get("binding") or {}).get("relation"),
           "deviation_vs_archive": {k: (v["metrics"] or {}).get(k) for k in ("est_pos_m", "est_yaw_rad", "obstacle_pos_m", "refusal_margin_m")}}
    lib = rec.get("library")
    out["library"] = None if not lib else {a: ({"available": (x.get("decision") or {}).get("available"), "action": ((x.get("decision") or {}).get("plan") or {}).get("action"),
                                                "why": (x.get("decision") or {}).get("why")} if "decision" in x else {"missing": x.get("missing")})
                                           for a, x in (lib.get("arms") or {}).items()}
    d = rec.get("diag")
    if d and d.get("at_S"):
        truth = d["at_S"]["truth"]
        nm = name_map(e0, truth)
        out["truth"] = {"names": nm, "poses": {o: [p[0], p[1], p[3]] for o, p in truth.items()},
                        "physics_digest_at_S": d["at_S"]["parts"].get("physics"), "deployed_steps_at_S": d["at_S"].get("deployed_steps_at_S"),
                        "reset_state_hash": (d.get("reset") or {}).get("state_hash"), "reset_physics_digest": (d.get("reset") or {}).get("physics_digest")}
        out["error"] = [{"object": nm[i], "pos_m": math.hypot(s[0] - truth[nm[i]][0], s[1] - truth[nm[i]][1]), "yaw_rad": wrap(s[2] - truth[nm[i]][3])}
                        for i, s in enumerate(e0["st"])]
        out["instrumentation_errors"] = d.get("instrumentation_errors")
        out["policy_requests"] = len(d.get("policy") or []) if "policy" in d or d.get("policy_tap") else None
    try:                                                                # the opportunity on this capture (deployed clearance code)
        import p1b_opportunity as OP
        names = list((d or {}).get("at_S", {}).get("truth") or []) or None
        if names:
            k = json.dumps([e0["st"], e0.get("obstacles"), e0.get("moves_left")])   # identical estimates: one search
            if k not in _OPP:
                _OPP[k] = OP.classify(RA._case({"runtime": rec["runtime"], "episode": rec["episode"]}, names))
            cl = _OPP[k]
            out["opportunity"] = {k: cl.get(k) for k in ("category", "min_clearance_m", "relaxed_min_clearance_m", "budget_stopped")}
    except Exception as x:  # noqa: BLE001  (reported, not hidden)
        out["opportunity"] = {"error": f"{type(x).__name__}: {x}"[:200]}
    return out


def first_difference(da, db):
    """Where two captures first differ, by level. Policy requests are compared in order; the physical state by the
    per-step digests."""
    t = RA.truth_ab(da, db)
    pa, pb = da.get("policy") or [], db.get("policy") or []
    out = {"reset_equal": t["reset_hash_equal"] and t["reset_physics_equal"], "first_action_step": t["first_action_divergence"],
           "first_physics_step": t["first_digest_divergence"], "divergence": t["divergence"], "action_diff_at_first": t.get("action_diff_at_first"),
           "physics_at_S_equal": t["S"]["physics_equal"], "truth_max_pos_m": t["S"]["truth_max_pos_m"], "truth_max_yaw_rad": t["S"]["truth_max_yaw_rad"],
           "policy_requests": [len(pa), len(pb)]}
    for k, (x, y) in enumerate(zip(pa, pb)):
        f = {n: x.get(n) == y.get(n) for n in ("request", "state", "goal", "seed", "other", "chunk")}
        f["images"] = {c: x["images"].get(c) == y["images"].get(c) for c in x.get("images") or {}}
        if not all(f[n] for n in ("request", "chunk")):
            out["first_policy_difference"] = {"request_index": k, "deployed_step": [x.get("deployed_step"), y.get("deployed_step")],
                                              "request_equal": f["request"], "images_equal": f["images"], "state_equal": f["state"],
                                              "goal_equal": f["goal"], "seed_equal": f["seed"], "other_equal": f["other"], "output_equal": f["chunk"]}
            break
    else:
        out["first_policy_difference"] = None
    return out


def _dist(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"n": len(xs), "min": min(xs), "max": max(xs), "median": statistics.median(xs), "mean": statistics.fmean(xs),
            "sd": statistics.pstdev(xs) if len(xs) > 1 else 0.0, "values": xs}


def analyze(evidence=EVIDENCE):
    recs, missing = records(evidence)
    arch = {"e0": recs[0]["runtime"]["e0"], "episode": recs[0]["episode"]}
    per = [per_record(r, arch) for r in recs]
    new = [(r, p) for r, p in zip(recs, per) if r["source"] == "ATT3-P1b-D09"]
    fresh = [p for p in per if p["label"] != "archive"]
    i = per[0]["refused_object"]
    out = {"schema": "att3.p1b.d09_results.v1", "case": D.CASE, "key": D.case_entry()["key"], "captures_planned": D.N_CAPTURES,
           "captures_with_refusal": len(new), "missing": missing, "records": per}
    # the distribution over the ten captures (and over every fresh capture, for reference)
    def dist(ps):
        return {"refused_object_yaw_estimate_rad": _dist([p["estimate"][i][2] for p in ps]),
                "margin_m": _dist([p["margin_m"] for p in ps]),
                "margin_change_vs_archive_m": _dist([p["deviation_vs_archive"]["refusal_margin_m"] for p in ps]),
                "yaw_deviation_vs_archive_rad": _dist([p["deviation_vs_archive"]["est_yaw_rad"] for p in ps]),
                "pos_deviation_vs_archive_m": _dist([p["deviation_vs_archive"]["est_pos_m"] for p in ps]),
                "classes": {c: sum(p["class_vs_archive"] == c for p in ps) for c in "ABCD"}}
    out["distribution_ten_captures"] = dist([p for _, p in new])
    out["distribution_all_fresh_captures"] = dist(fresh)
    # physical against perceived yaw, per object, over the records with truth
    wt = [p for p in per if p.get("truth")]
    phys = {}
    for p in wt:
        for k, e in enumerate(p["error"]):
            o = e["object"]
            phys.setdefault(o, {"true_yaw": [], "est_yaw": [], "yaw_error": [], "pos_error": [], "true_xy": []})
            phys[o]["true_yaw"].append(p["truth"]["poses"][o][2])
            phys[o]["est_yaw"].append(p["estimate"][k][2])
            phys[o]["yaw_error"].append(e["yaw_rad"])
            phys[o]["pos_error"].append(e["pos_m"])
            phys[o]["true_xy"].append(p["truth"]["poses"][o][:2])
    out["physical_vs_perceived"] = {
        o: {"n": len(v["true_yaw"]),
            "true_yaw_range_rad": max(abs(wrap(a - v["true_yaw"][0])) for a in v["true_yaw"]),
            "true_pos_range_m": max(math.hypot(a[0] - v["true_xy"][0][0], a[1] - v["true_xy"][0][1]) for a in v["true_xy"]),
            "est_yaw_range_rad": max(abs(wrap(a - b)) for a in v["est_yaw"] for b in v["est_yaw"]),
            "yaw_error_rad": _dist(v["yaw_error"]), "pos_error_m": _dist(v["pos_error"])} for o, v in phys.items()}
    # where captures first differ (each of the ten against the first of them)
    if new:
        base = new[0][0]["diag"]
        out["first_difference_vs_first_capture"] = {r["label"]: first_difference(base, r["diag"]) for r, _ in new[1:] if r["diag"] and base}
        groups = {}
        for r, p in new:
            groups.setdefault((p.get("truth") or {}).get("physics_digest_at_S"), []).append(
                {"label": r["label"], "yaw": p["estimate"][i][2], "margin_m": p["margin_m"], "estimate": p["estimate"]})
        out["by_physical_state_at_S"] = [{"physics_digest_at_S": k, "n": len(g), "labels": [x["label"] for x in g],
                                          "estimates_identical": all(x["estimate"] == g[0]["estimate"] for x in g),
                                          "refused_object_yaw_estimates": sorted({x["yaw"] for x in g}), "margins_m": sorted({x["margin_m"] for x in g})}
                                         for k, g in groups.items()]
    # the failure opportunity across the records
    ident = lambda p: json.dumps({k: p[k] for k in ("refused_object", "target", "feasible", "tau_m", "blocking", "replan", "moves_left", "look_index",  # noqa: E731
                                                    "moves", "plan_actions")} | {"neighbour": p["binding"]["neighbour"], "phase": p["binding"]["phase"],
                                                                                "part": p["binding"]["part"]}, sort_keys=True)
    out["opportunity"] = {
        "decision_identity_equal_in_every_record": len({ident(p) for p in per}) == 1,
        "identity_differs_vs_archive": {p["label"]: p["identity_differs"] for p in per if p["identity_differs"]},
        "steps_spent": sorted({p["steps_spent"] for p in per}),
        "binding_candidates": sorted({p["binding"]["candidate"] for p in per}),
        "margin_sign_negative_in_every_record": all(isinstance(p["margin_m"], (int, float)) and p["margin_m"] < 0 for p in per),
        "least_infeasible_margin_m": max(p["margin_m"] for p in per), "tau_m": per[0]["tau_m"],
        "categories": {p["label"]: (p.get("opportunity") or {}).get("category") for p in per if p.get("opportunity")},
        "relaxed_min_clearance_m": {p["label"]: (p.get("opportunity") or {}).get("relaxed_min_clearance_m") for p in per if p.get("opportunity")},
        "library_availability": {p["label"]: {a: x.get("available", "missing") for a, x in p["library"].items()} for p in per if p.get("library")}}
    return out


def main(argv):
    out = analyze(Path(argv[1]) if len(argv) > 1 else EVIDENCE)
    RESULTS.write_text(json.dumps(out, indent=1, default=str) + "\n")
    i = out["records"][0]["refused_object"]
    print("label            class  yaw_est   margin_mm  true_yaw  yaw_err_mrad  binding  category relaxed_mm")
    for p in out["records"]:
        t, e = p.get("truth"), p.get("error")
        o = p.get("opportunity") or {}
        print(f"{p['label']:<16} {p['class_vs_archive']:<5} {p['estimate'][i][2]:+.4f}  {p['margin_m'] * 1e3:+8.2f}  "
              f"{(t['poses'][t['names'][i]][2] if t else float('nan')):+.4f}  {(e[i]['yaw_rad'] * 1e3 if e else float('nan')):+8.1f}  "
              f"{p['binding']['candidate'][-5:]}  {o.get('category')}  {(o.get('relaxed_min_clearance_m') or float('nan')) * 1e3:+.2f}")
    for k in ("distribution_ten_captures", "physical_vs_perceived", "by_physical_state_at_S", "first_difference_vs_first_capture", "opportunity", "missing"):
        print(k, json.dumps(out.get(k), default=str)[:3000])


if __name__ == "__main__":
    main(sys.argv)
