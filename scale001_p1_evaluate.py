#!/usr/bin/env python3
"""SCALE001-M3-P1 frozen local evaluation of a provider on one partition (operator side; labels used only here).

  python scale001_p1_evaluate.py <provider.py> <partition> <condition> <out_dir>

Runs the provider (scale001_p1_runner, sandboxed) on every staged view of views/<partition>, scores it with the frozen
rho0 and the visibility cameras of the condition, evaluates the frozen gate (privileged violations = audit_view
violations of the views + absolute paths outside /cap and /view in the provider source), and records CPU wall time and
peak RSS of this process tree."""
import json
import re
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_p1_runner as RN  # noqa: E402
import scale001_p1_scorer as SC  # noqa: E402

P1 = RN.VIEWS.parent
FROZEN = json.loads((ROOT / "docs/scale001/p1/frozen_protocol.json").read_text())


def truth_for(views):
    T = {}
    for v in views:
        ids = {RN.item_id(v, ep.name, f) for ep in v.iterdir() if ep.is_dir() for f in ep.glob("s*.npz")}
        T.update({i: t for i, t in SC.truth(P1 / v.name).items() if i in ids})
    return T


def privileged_violations(provider, views):
    src = Path(provider).read_text()
    paths = [p for p in re.findall(r"""['"](/[A-Za-z_][^'"]*)['"]""", src) if not p.startswith(("/cap", "/view"))]
    audit = [x for v in views for x in RN.audit_view(v)["violations"]]
    return len(paths) + len(audit), {"source_paths": paths, "view_audit": audit}


def main(provider, part, cond, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    views = sorted(p for p in (RN.VIEWS / part).iterdir() if p.is_dir())
    t0 = time.time()
    summ = RN.run(provider, out / f"estimates_{part}_{cond}.jsonl", cond, views)
    est = {e["item"]: e for e in map(json.loads, open(out / f"estimates_{part}_{cond}.jsonl"))}
    T = truth_for(views)
    m, per = SC.score(T, est, rho0=FROZEN["visibility"]["rho0"], cams=RN.CONDITIONS[cond][0])
    m["privileged_violations"], m["privileged_detail"] = privileged_violations(provider, views)
    g = SC.gate(m, FROZEN["gate"])
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    m["resources"] = {"wall_s": round(time.time() - t0, 1), "children_cpu_s": round(ru.ru_utime + ru.ru_stime, 1), "children_peak_rss_mb": round(ru.ru_maxrss / 1024, 1), "gpu": "none (CPU only)"}
    res = {"provider": str(provider), "provider_sha256": summ["provider_sha256"], "partition": part, "condition": cond, "gate": g, "metrics": m, "capabilities": summ["capabilities"]}
    json.dump(res, open(out / f"eval_{part}_{cond}.json", "w"), indent=1, default=str)
    json.dump(per, open(out / f"per_item_{part}_{cond}.json", "w"), default=str)
    print(json.dumps({"partition": part, "condition": cond, "gate_pass": g["pass"], "sample": g["sample"], "counts": m["counts"], "coverage": {k: round(v, 3) for k, v in m["coverage"].items()},
                      "visible": {k: round(v, 4) for k, v in m["error_m"].get("visible", {}).items()}, "absent_abstention": m.get("absent_abstention"), "latency_p95": m["latency_s"].get("p95"),
                      "visible_scenes": m["visible_scenes"], "absent_scenes": m["absent_scenes"], "privileged_violations": m["privileged_violations"]}))


if __name__ == "__main__":
    main(*sys.argv[1:5])
