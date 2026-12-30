#!/usr/bin/env python3
"""SCALE001-M3-P1-D1 summary tables (post-hoc diagnosis; evaluation-only; CPU; stdlib only). Joins the D1 evaluation
outputs (scale001_d1_metrics.py), the replay traces (scale001_d1_trace.py) and the event coverage
(scale001_d1_events.py) per scenario, per scene (with its evaluation-only mug model id) and per condition. No provider is
run and nothing here feeds a provider.

  python3 scale001_d1_report.py <out.json>
  .../policy-venv/bin/python scale001_d1_report.py boundary <out.json>     information-boundary verification
  .../policy-venv/bin/python scale001_d1_report.py reject <provider.py> <first> <last> <view_episode_dir> <n_kf> <out.json>
      which `return False` lines (first..last) of the provider's detection tests reject on the first n keyframes. Runs an
      in-memory copy in which each such line also records its line number; the provider file is not modified and the
      instrumented copy is never evaluated or scored."""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
D1 = Path("/home/user/workspace/robot_policy/external/scale001/out/p1d1")
PLAN = ROOT / "docs/scale001/p1d1/plan_main_controlled.json"
PARTS = ("d1_acquisition", "d1_diagnostic")
CONDS = ("rgbd", "depth_noise", "depth_edges", "depth_holes", "head_rgbd", "rgb")


def seed_of(ep):
    return int(ep.split("_seed")[1].split("_")[0])


def main(out):
    plan = {e["seed"]: e for e in json.load(open(PLAN))["episodes"]}
    model = {}
    for f in D1.glob("main_*/labels/label_*.jsonl"):
        model[seed_of(f.name)] = json.loads(open(f).readline()).get("mug_model_id")
    res = {"status": "post-hoc diagnosis of the D1 enriched challenge distribution; NOT validation; no promotion", "conditions": {}, "per_scene": {}, "by_scenario": {}}
    for prov in ("v3", "v6", "ref"):
        for part in PARTS:
            for cond in CONDS:
                f = D1 / "eval" / prov / f"d1_{part}_{cond}.json"
                if not f.exists():
                    continue
                d = json.load(open(f))
                m, x = d["metrics"], d["d1"]
                vis = m["error_m"].get("visible", {})
                res["conditions"][f"{prov}|{part}|{cond}"] = {
                    "visible_n": vis.get("n"), "median_m": vis.get("median"), "p90_m": vis.get("p90"), "coverage_visible": m["coverage"].get("visible"),
                    "absent_abstention": m["absent_abstention"], "stale": {k: x["stale"].get(k) for k in ("intervals", "max_kf", "keyframes")},
                    "reacquisition_never": x["reacquisition"].get("never"), "reacquisition_events": x["reacquisition"].get("events"),
                    "empty_grasp_false_attachment": [x["empty_grasp_false_attachment"].get("estimate_followed_gripper"), x["empty_grasp_false_attachment"].get("events")],
                    "worst_scene_p90_m": x["scene_balanced"].get("worst_scene_p90"), "latency_p95_s": m["latency_s"].get("p95"), "privileged_violations": m["privileged_violations"]}
            # per scene (rgbd): visible coverage and error, including scenes without any report (excluded by scene_balanced)
            est = D1 / "eval" / prov / f"estimates_{part}_rgbd.jsonl"
            if not est.exists():
                continue
            sb = json.load(open(D1 / "eval" / prov / f"d1_{part}_rgbd.json"))["d1"]["scene_balanced"]["per_scene"]
            stat = collections.defaultdict(collections.Counter)
            for e in map(json.loads, open(est)):
                ep = e["item"].split("/")[1]
                if ep.startswith("hanging_mug"):
                    stat[seed_of(ep)][e["status"]] += 1
            for s, c in stat.items():
                row = res["per_scene"].setdefault(str(s), {"partition": part, "scenario": plan[s]["scenario"], "mug_model_id_eval_only": model.get(s)})
                q = sb.get(f"hanging_mug|{s}")
                row[prov] = {"status_counts": dict(c), "visible_reports_n": q["n"] if q else 0, "p90_m": q["p90"] if q else None}
    for prov in ("v3", "v6"):
        agg = collections.defaultdict(lambda: {"episodes": 0, "keyframes": 0, "wrong_report_kf": 0, "max_run_kf": 0, "tags": collections.Counter()})
        for part in PARTS:
            f = D1 / "analysis" / "trace" / f"{prov}_{part}_summary.json"
            for ep, v in json.load(open(f)).items():
                a = agg[plan[seed_of(ep)]["scenario"]]
                a["episodes"] += 1
                a["keyframes"] += v["keyframes"]
                for iv in v["wrong_report_intervals"]:
                    a["wrong_report_kf"] += iv["keyframes"]
                    a["max_run_kf"] = max(a["max_run_kf"], iv["keyframes"])
                    a["tags"].update(iv["tags"])
        res["by_scenario"][prov] = {k: {**v, "tags": dict(v["tags"])} for k, v in sorted(agg.items())}
    cov = json.load(open(D1 / "analysis" / "coverage_d1.json"))
    res["event_coverage"] = {"totals": cov["totals"], "counts": cov["counts"], "closed_opening_median": cov["closed_opening_median"]}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"conditions": len(res["conditions"]), "scenes": len(res["per_scene"])}))


def _ints(spec):
    out = set()
    for x in spec if isinstance(spec, list) else [spec]:
        if isinstance(x, str) and "-" in x:
            a, b = map(int, x.split("-"))
            out |= set(range(a, b + 1))
        else:
            out.add(int(x))
    return out


def boundary(out):
    """(1) every staged D1 provider-input file passes the unchanged P1 audit (whitelisted arrays only, no label/mask/
    pose/segmentation file); (2) every D1 seed (collected, staged, pilot) lies outside all protected pools; (3) every
    provider evaluation run reports 0 privileged violations; (4) no container log mentions an ANTHROPIC variable."""
    sys.path.insert(0, str(ROOT))
    import scale001_d1_stage  # noqa: F401  (D1 view root)
    import scale001_p1_runner as RN
    fz = json.load(open(ROOT / "docs/scale001/p1d1/frozen_d1.json"))["seeds"]["protected_pools_never_used"]
    protected = set().union(*(_ints(v) for k, v in fz.items() if k != "d1_pilots"))
    audits = [RN.audit_view(c) for part in PARTS for c in sorted((D1 / "views" / part).iterdir()) if c.is_dir()]
    extra = [str(f.relative_to(D1)) for part in PARTS for f in (D1 / "views" / part).iterdir() if not f.is_dir() and f.name != "index.json"]
    idx_keys = sorted({k for part in PARTS for k in json.load(open(D1 / "views" / part / "index.json"))})
    seeds = {seed_of(f.name) for f in D1.glob("*/labels/label_*.jsonl")} | {seed_of(ep.name) for part in PARTS for ep in (D1 / "views" / part).glob("*/*")}
    priv = {str(f.relative_to(D1)): json.load(open(f))["metrics"]["privileged_violations"] for f in sorted(D1.glob("eval/*/d1_*.json"))}
    logs = sorted(D1.glob("*/driver.log"))
    res = {"view_collections_audited": len(audits), "partition_level_files_other_than_index": extra, "index_json_keys": idx_keys, "view_files_audited": sum(a["files"] for a in audits), "view_violations": [v for a in audits for v in a["violations"]],
           "d1_seeds": sorted(seeds), "d1_seeds_in_protected_pools": sorted(seeds & protected), "d1_seeds_outside_9500_9599": sorted(s for s in seeds if not 9500 <= s <= 9599),
           "protected_pool_size": len(protected), "eval_runs": len(priv), "eval_runs_with_privileged_violations": {k: v for k, v in priv.items() if v},
           "driver_logs": len(logs), "driver_logs_mentioning_anthropic": sum("ANTHROPIC" in f.read_text(errors="ignore") for f in logs),
           "labels_location": "out/p1d1/<collection>/labels (never under out/p1d1/views; never mounted into a provider run)"}
    res["pass"] = not (res["view_violations"] or extra or idx_keys != ["collections", "layout"] or res["d1_seeds_in_protected_pools"] or res["d1_seeds_outside_9500_9599"]
                       or res["eval_runs_with_privileged_violations"] or res["driver_logs_mentioning_anthropic"])
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "d1_seeds"}))
    return res


def reject(provider, first, last, ep_dir, n_kf, out):
    sys.path.insert(0, str(ROOT))
    import scale001_d1_trace as TR
    src = Path(provider).read_text().splitlines()
    code = ["_WHY = []"] + [(l[:len(l) - len(l.lstrip())] + f"_WHY.append({i}); return False") if int(first) <= i <= int(last) and l.strip() == "return False" else l
                           for i, l in enumerate(src, 1)]
    g = {"__name__": "__provider__"}
    exec(compile("\n".join(code), "instrumented", "exec"), g)
    p, ep = g["ObjectLocalizer"](), Path(ep_dir)
    p.reset()
    rows = []
    for f in sorted(ep.glob("s*.npz"))[:int(n_kf)]:
        g["_WHY"].clear()
        o = p.localize(TR.obs_of(f, TR.RN.CONDITIONS["rgbd"][0], "raw", f"{ep.parent.name}/{ep.name}/{f.stem}"), {"description": "mug"})
        rows.append({"keyframe": f.stem, "status": o["status"], "rejected_at": {f"line {k}: {src[k - 2].strip()}": v for k, v in collections.Counter(g["_WHY"]).items()}})
    res = {"provider": str(provider), "episode": str(ep.relative_to(D1)), "status": "post-hoc diagnosis; instrumented in-memory copy; not a provider", "rows": rows}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(rows))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "boundary":
        boundary(a[1])
    elif len(a) == 7 and a[0] == "reject":
        reject(*a[1:])
    elif len(a) == 1:
        main(a[0])
    else:
        sys.exit(__doc__)
