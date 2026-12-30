"""ATT3-P1b-REP offline analysis (CPU; designer-only; reads simulator truth for diagnosis only; never agent-facing).

  python p1b_rep_analysis.py            print the summary
  python p1b_rep_analysis.py write      also write p1b_rep_results.json

Compares, per development case (the task is the unit), three records of the same refusal: P1a's archive (attempt 2),
capture A and capture B (p1b_rep.py, fresh processes). Pairs: archive-A, archive-B, A-B, reported by observation
level. Measures the decision context (discrete identity), the estimates, the geometry and margins, the episode, and for
A-B the simulator truth (initial scene, step-by-step trajectory, physical state at S). Re-evaluates the six original E1
witness sequences (unchanged) and the opportunity category on each capture with the deployed clearance code.

Nothing here tunes a witness or a threshold; the proposal of an equivalence criterion is in P1B_REP_RESULTS.md."""
import gzip
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
for _p in (HERE.parent / "p1a", HERE, ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

OUT_DIR = ROOT / "out/att3p1b_rep"
RESULTS = HERE / "p1b_rep_results.json"
LABELS = ("archive", "A", "B")
PAIRS = (("archive", "A"), ("archive", "B"), ("A", "B"))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ------------------------------------------------------------------ loading (development cases only)
def _rows(stage):
    out = {}
    for f in sorted(Path(stage).glob("w*_P1A.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                side = Path(stage) / f"w{int(r['job']):02d}_DIAG.json.gz"
                out[r["key"]] = (r, json.loads(gzip.open(side, "rt").read()) if side.exists() else None)
    return out


def load(out_dir=OUT_DIR, archive=None):
    """{case: {"key", "level", "archive": rec, "A": rec, "B": rec}} with rec = {"runtime", "episode", "captures",
    "goals_S", "diag"}; a missing capture is None (reported, never replaced)."""
    import p1b_q0 as Q
    arch = archive if archive is not None else Q.dev_rows()
    caps = {"A": _rows(Path(out_dir) / "roundrepa"), "B": _rows(Path(out_dir) / "roundrepb")}
    cases = {}
    for e in Q.dev_panel():
        k = e["key"]
        a = arch.get(k)
        c = {"key": k, "level": e["level"], "archive": None if a is None else {
            "runtime": a["branches"]["refusal"]["runtime"], "episode": a["episode"], "captures": a.get("captures"),
            "goals_S": a["branches"].get("goals_S"), "diag": None}}
        for lab, rows in caps.items():
            x = rows.get(k)
            exp = ((x[0].get("branches") or {}).get("export") or {}) if x else {}
            c[lab] = None if not exp.get("runtime") else {
                "runtime": exp["runtime"], "st_c": exp.get("st_c"), "episode": x[0].get("episode"), "captures": x[0].get("captures"),
                "goals_S": ((x[1] or {}).get("at_S") or {}).get("goals_S"), "diag": x[1], "safety_stop": x[0].get("safety_stop"),
                "seconds": x[0].get("seconds")}
        cases[e["case"]] = c
    return cases


# ------------------------------------------------------------------ comparisons
def _num(a, b):
    if a is None or b is None:
        return None
    return abs(float(a) - float(b))


def _maxn(xs):
    xs = [x for x in xs if x is not None]
    return max(xs) if xs else None


def est_diff(sa, sb):
    """Per object: position difference (m) and wrapped yaw difference (rad)."""
    if not sa or not sb or len(sa) != len(sb):
        return None
    return [{"pos_m": math.hypot(a[0] - b[0], a[1] - b[1]), "yaw_rad": abs(wrap(a[2] - b[2]))} for a, b in zip(sa, sb)]


def obstacle_diff(oa, ob):
    oa, ob = oa or [], ob or []
    if len(oa) != len(ob):
        return {"count_equal": False, "n": [len(oa), len(ob)], "max_pos_m": None, "max_size_m": None}
    return {"count_equal": True, "n": [len(oa), len(ob)],
            "max_pos_m": _maxn(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(oa, ob)) or 0.0,
            "max_size_m": _maxn(abs(a[2] - b[2]) for a, b in zip(oa, ob) if len(a) > 2 and len(b) > 2) or 0.0}


def blocking(e0):
    sens = e0.get("sensitivity") or {}
    cb = sens.get("clearance_binding") or {}
    return {"blocking": sorted(sens.get("blocking") or []), "binding_neighbour": cb.get("neighbour"), "binding_phase": cb.get("phase"),
            "binding_candidate": cb.get("candidate"), "blocking_neighbour": e0.get("blocking_neighbour")}


def discrete(rec):
    """The discrete decision and task identity at the refusal (what a comparable historical refusal must share)."""
    e0, ep = rec["runtime"]["e0"], rec["episode"] or {}
    rf = ep.get("refusals") or []
    return {"object": e0.get("object"), "caller": e0.get("caller"), "look_index": e0.get("look_index"), "moves_left": e0.get("moves_left"),
            "steps_spent": e0.get("steps_spent"), "moved_since_plan": e0.get("moved_since_plan"), "tau_m": e0.get("tau_m"),
            "replan_action": (e0.get("deployed_replan") or {}).get("action"), "replan_reason": (e0.get("deployed_replan") or {}).get("reason"),
            "feasible": (e0.get("slack") or {}).get("feasible"), **blocking(e0), "n_objects": len(e0.get("st") or []),
            "candidate_ids": sorted(c["id"] for c in (e0.get("slack") or {}).get("candidates") or []),
            "episode_end": ep.get("end"), "moves": [(m.get("object"), m.get("candidate"), m.get("buffer"), m.get("complete")) for m in ep.get("moves") or []],
            "n_plans": len(ep.get("plans") or []), "plan_actions": [p.get("action") for p in ep.get("plans") or []],
            "refusals": [(x.get("after_moves"), x.get("object"), json.dumps(x.get("checks"), sort_keys=True)) for x in rf],
            "goals_S": rec.get("goals_S"), "event": (ep.get("event") or {}).get("kind"),
            "event_objects": [m.get("object") for m in (ep.get("event") or {}).get("moved") or []]}


def numeric(ra, rb):
    ea, eb = ra["runtime"]["e0"], rb["runtime"]["e0"]
    sa, sb = ea.get("slack") or {}, eb.get("slack") or {}
    ca = {c["id"]: c for c in sa.get("candidates") or []}
    cb = {c["id"]: c for c in sb.get("candidates") or []}
    cand = {f: _maxn(_num(ca[i].get(f), cb[i].get(f)) for i in set(ca) & set(cb)) for f in ("grasp_m", "place_m", "joint_rad")}
    ed = est_diff(ea.get("st"), eb.get("st"))
    ma, mb = (ra["episode"] or {}).get("moves") or [], (rb["episode"] or {}).get("moves") or []
    pa = [s for p in (ra["episode"] or {}).get("plans") or [] for s in p.get("steps") or []]
    pb = [s for p in (rb["episode"] or {}).get("plans") or [] for s in p.get("steps") or []]
    eva = ((ra["episode"] or {}).get("event") or {}).get("moved") or []
    evb = ((rb["episode"] or {}).get("event") or {}).get("moved") or []
    return {
        "estimate": ed, "est_max_pos_m": _maxn(d["pos_m"] for d in ed or []), "est_max_yaw_rad": _maxn(d["yaw_rad"] for d in ed or []),
        "refused_object_pos_m": ed[int(ea["object"])]["pos_m"] if ed and ea.get("object") == eb.get("object") else None,
        "refused_object_yaw_rad": ed[int(ea["object"])]["yaw_rad"] if ed and ea.get("object") == eb.get("object") else None,
        "radius_max_m": _maxn(_num(a, b) for a, b in zip(ea.get("rad") or [], eb.get("rad") or [])),
        "obstacles": obstacle_diff(ea.get("obstacles"), eb.get("obstacles")),
        "target_pos_m": math.hypot(ea["target"][0] - eb["target"][0], ea["target"][1] - eb["target"][1]) if ea.get("target") and eb.get("target") else None,
        "target_yaw_rad": abs(wrap(ea["target"][2] - eb["target"][2])) if ea.get("target") and eb.get("target") else None,
        "geometry_margin_m": _num(sa.get("geometry_m"), sb.get("geometry_m")), "geometry_margin": [sa.get("geometry_m"), sb.get("geometry_m")],
        "carry_m": _num(sa.get("carry_m"), sb.get("carry_m")),
        "binding_margin": [((ea.get("sensitivity") or {}).get("clearance_binding") or {}).get("margin_m"),
                           ((eb.get("sensitivity") or {}).get("clearance_binding") or {}).get("margin_m")],
        "candidate_max": cand,
        "move_xy_err_m": _maxn(_num(x.get("xy_err_m"), y.get("xy_err_m")) for x, y in zip(ma, mb)),
        "move_steps": [[x.get("steps"), y.get("steps")] for x, y in zip(ma, mb)],
        "plan_target_m": _maxn(math.hypot(x["target"][0] - y["target"][0], x["target"][1] - y["target"][1]) for x, y in zip(pa, pb)),
        "event_to_m": _maxn(math.hypot(x["to"][0] - y["to"][0], x["to"][1] - y["to"][1]) for x, y in zip(eva, evb)),
        "evidence_digest_equal": [c.get("evidence_digest") for c in ra.get("captures") or []] == [c.get("evidence_digest") for c in rb.get("captures") or []],
        "episode_steps": [(ra["episode"] or {}).get("steps"), (rb["episode"] or {}).get("steps")]}


def truth_ab(da, db):
    """A vs B from simulator truth: initial scene, trajectory, physical state at S (diagnosis only)."""
    if not da or not db:
        return None
    out = {"instrumentation_errors": [da.get("instrumentation_errors"), db.get("instrumentation_errors")]}
    ra, rb = da.get("reset") or {}, db.get("reset") or {}
    out["reset_hash_equal"] = ra.get("state_hash") is not None and ra.get("state_hash") == rb.get("state_hash")
    out["reset_physics_equal"] = ra.get("physics_digest") is not None and ra.get("physics_digest") == rb.get("physics_digest")
    out["reset_truth_max_m"] = _maxn(math.hypot(ra["truth"][o][0] - rb["truth"][o][0], ra["truth"][o][1] - rb["truth"][o][1])
                                     for o in set(ra.get("truth") or {}) & set(rb.get("truth") or {}))
    sa, sb = da.get("steps") or {}, db.get("steps") or {}
    ga, gb, aa, ab = sa.get("digests") or [], sb.get("digests") or [], sa.get("actions") or [], sb.get("actions") or []
    first_d = next((i for i, (x, y) in enumerate(zip(ga, gb)) if x != y), None)
    first_a = next((i for i, (x, y) in enumerate(zip(aa, ab)) if x != y), None)
    out["n_steps"] = [len(ga), len(gb)]
    out["first_digest_divergence"] = first_d if first_d is not None or len(ga) == len(gb) else min(len(ga), len(gb))
    out["first_action_divergence"] = first_a if first_a is not None or len(aa) == len(ab) else min(len(aa), len(ab))
    if out["first_action_divergence"] is not None and out["first_action_divergence"] < min(len(aa), len(ab)):
        i = out["first_action_divergence"]
        out["action_diff_at_first"] = max(abs(x - y) for x, y in zip(aa[i], ab[i]))
    fd, fa = out["first_digest_divergence"], out["first_action_divergence"]
    out["divergence"] = ("none" if fd is None and fa is None else
                         "action_first" if fa is not None and (fd is None or fa <= fd) else "physics_first")
    xa, xb = da.get("at_S") or {}, db.get("at_S") or {}
    pa, pb = xa.get("parts") or {}, xb.get("parts") or {}
    out["S"] = {"physics_equal": pa.get("physics") is not None and pa.get("physics") == pb.get("physics"),
                "rng_equal": pa.get("rng") is not None and pa.get("rng") == pb.get("rng"),
                "graph_equal": pa.get("graph") is not None and pa.get("graph") == pb.get("graph"),
                "hash_equal": xa.get("hash") is not None and xa.get("hash") == xb.get("hash"),
                "contacts_equal": xa.get("contacts") == xb.get("contacts"),
                "deployed_steps_at_S": [xa.get("deployed_steps_at_S"), xb.get("deployed_steps_at_S")]}
    ta, tb = xa.get("truth") or {}, xb.get("truth") or {}
    common = set(ta) & set(tb)
    out["S"]["truth_max_pos_m"] = _maxn(math.hypot(ta[o][0] - tb[o][0], ta[o][1] - tb[o][1]) for o in common)
    out["S"]["truth_max_yaw_rad"] = _maxn(abs(wrap(ta[o][3] - tb[o][3])) for o in common if len(ta[o]) > 3)
    return out


def pair(c, x, y):
    ra, rb = c.get(x), c.get(y)
    if ra is None or rb is None:
        return {"missing": [lab for lab, r in ((x, ra), (y, rb)) if r is None]}
    da, db = discrete(ra), discrete(rb)
    diff = sorted(k for k in da if da[k] != db[k])
    out = {"discrete_differs": diff, "discrete": {k: [da[k], db[k]] for k in diff}, "numeric": numeric(ra, rb)}
    if (x, y) == ("A", "B"):
        out["truth"] = truth_ab(ra.get("diag"), rb.get("diag"))
    return out


# ------------------------------------------------------------------ the witnesses and the opportunity category on each capture
def _case(rec, names):
    import p1b_opportunity as OP
    return OP.case_from_row({"branches": {"refusal": {"runtime": rec["runtime"]}}, "episode": rec["episode"]}, names)


def names_of(c):
    for lab in ("A", "B"):
        d = (c.get(lab) or {}).get("diag") or {}
        t = (d.get("at_S") or {}).get("truth")
        if t:
            return list(t)
    return None


def witness_on(case, seq):
    """An original witness sequence (unchanged) step by step on a capture's estimate with the deployed clearance:
    per-step clearance with the witness's closing axis, transport and goal checks."""
    import p1b_interface as I
    import p1b_opportunity as OP
    m = OP._model(case)
    st = list(case["st"])
    steps = []
    for s in seq:
        i, tgt = int(s["object"]), tuple(s["target"])
        v, _ = OP.move_slack(case, m, i, tuple(st), tgt, (float(s["axis_deg"]),))
        steps.append({"object": i, "clearance_m": None if v is None else round(v, 6), "transport_ok": v is not None,
                      "archived_clearance_m": s.get("clearance_m")})
        st[i] = tgt
    sat = {i: OP.satisfied(case, i, st[i]) for i in case["goals"]}
    ok = all(x["transport_ok"] and x["clearance_m"] >= 0 for x in steps) and all(v is not False for v in sat.values())
    mins = [x["clearance_m"] for x in steps if x["clearance_m"] is not None]
    return {"feasible": ok, "min_clearance_m": min(mins) if mins else None, "steps": steps,
            "goals_satisfied_at_end": sat, "moves_left": case["moves_left"], "length_ok": len(seq) <= case["moves_left"],
            "region_radius_m": I.REGION_RADIUS_M}


def opportunities(cases, classify=True):
    import p1b_opportunity as OP
    opp = json.loads((HERE / "p1b_opportunity.json").read_text())["cases"]
    out = {}
    for case, c in cases.items():
        names = names_of(c)
        o = opp.get(case) or {}
        rec = {"archive_category": o.get("category"), "archive_min_clearance_m": o.get("min_clearance_m"), "archive_fragile": o.get("fragile")}
        for lab in ("A", "B"):
            if c.get(lab) is None or names is None:
                rec[lab] = None
                continue
            cs = _case(c[lab], names)
            r = {}
            if o.get("category") == "E1":
                r["witness"] = witness_on(cs, o["sequence"])
            if classify:
                cl = OP.classify(cs)
                r["category"] = cl["category"]
                r["min_clearance_m"] = cl.get("min_clearance_m")
                r["relaxed_min_clearance_m"] = cl.get("relaxed_min_clearance_m")
                r["budget_stopped"] = cl.get("budget_stopped")
            rec[lab] = r
        out[case] = rec
    return out


# ------------------------------------------------------------------ summary (task = unit)
def summarize(cases, pairs):
    def dist(v):
        v = sorted(x for x in v if x is not None)
        if not v:
            return None
        q = lambda p: v[min(len(v) - 1, int(round(p * (len(v) - 1))))]   # noqa: E731
        return {"n": len(v), "min": v[0], "median": q(0.5), "p90": q(0.9), "max": v[-1]}
    out = {}
    for (x, y) in PAIRS:
        key = f"{x}-{y}"
        for lvl in ("all", "clean", "nominal"):
            ps = [pairs[c][key] for c in cases if lvl in ("all", cases[c]["level"]) and "numeric" in pairs[c][key]]
            out.setdefault(key, {})[lvl] = {
                "cases": len(ps), "missing": sum(1 for c in cases if lvl in ("all", cases[c]["level"]) and "missing" in pairs[c][key]),
                "discrete_identical": sum(1 for p in ps if not p["discrete_differs"]),
                "discrete_differs_fields": sorted({f for p in ps for f in p["discrete_differs"]}),
                "est_max_pos_m": dist(p["numeric"]["est_max_pos_m"] for p in ps),
                "est_max_yaw_rad": dist(p["numeric"]["est_max_yaw_rad"] for p in ps),
                "refused_object_pos_m": dist(p["numeric"]["refused_object_pos_m"] for p in ps),
                "obstacle_max_pos_m": dist(p["numeric"]["obstacles"]["max_pos_m"] for p in ps),
                "radius_max_m": dist(p["numeric"]["radius_max_m"] for p in ps),
                "geometry_margin_m": dist(p["numeric"]["geometry_margin_m"] for p in ps),
                "candidate_place_m": dist(p["numeric"]["candidate_max"]["place_m"] for p in ps),
                "candidate_joint_rad": dist(p["numeric"]["candidate_max"]["joint_rad"] for p in ps),
                "target_pos_m": dist(p["numeric"]["target_pos_m"] for p in ps),
                "evidence_digest_equal": sum(1 for p in ps if p["numeric"]["evidence_digest_equal"])}
    ab = [pairs[c]["A-B"].get("truth") for c in cases if pairs[c]["A-B"].get("truth")]
    out["A-B"]["truth"] = {"cases": len(ab), "reset_hash_equal": sum(1 for t in ab if t["reset_hash_equal"]),
                           "reset_physics_equal": sum(1 for t in ab if t["reset_physics_equal"]),
                           "divergence": {k: sum(1 for t in ab if t["divergence"] == k) for k in ("none", "action_first", "physics_first")},
                           "first_digest_divergence": [t["first_digest_divergence"] for t in ab],
                           "S_physics_equal": sum(1 for t in ab if t["S"]["physics_equal"]), "S_rng_equal": sum(1 for t in ab if t["S"]["rng_equal"]),
                           "S_graph_equal": sum(1 for t in ab if t["S"]["graph_equal"]), "S_hash_equal": sum(1 for t in ab if t["S"]["hash_equal"]),
                           "S_truth_max_pos_m": dist(t["S"]["truth_max_pos_m"] for t in ab),
                           "S_truth_max_yaw_rad": dist(t["S"]["truth_max_yaw_rad"] for t in ab)}
    return out


def analyze(out_dir=OUT_DIR, classify=True, archive=None):
    cases = load(out_dir, archive)
    pairs = {c: {f"{x}-{y}": pair(v, x, y) for x, y in PAIRS} for c, v in cases.items()}
    res = {"schema": "att3.p1b.rep.v1", "access": "designer only (simulator truth for offline diagnosis)",
           "levels": {c: v["level"] for c, v in cases.items()}, "keys": {c: v["key"] for c, v in cases.items()},
           "pairs": pairs, "summary": summarize(cases, pairs), "opportunities": opportunities(cases, classify),
           "seconds": {c: [(v.get(lab) or {}).get("seconds") for lab in ("A", "B")] for c, v in cases.items()}}
    return res


if __name__ == "__main__":
    r = analyze()
    if sys.argv[1:] == ["write"]:
        RESULTS.write_text(json.dumps(r, indent=1, default=str) + "\n")
    print(json.dumps(r["summary"], indent=1, default=str))
