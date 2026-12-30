#!/usr/bin/env python3
"""SCALE001-M3-P2 frozen evaluation of a detect_object_rgbd provider on one partition and condition (policy-venv; CPU).

  python scale001_p2_evaluate.py <provider.py> <acquisition|dev|confirmation> <condition> <out_dir> [--determinism] [--point]

Writes <out_dir>/estimates_<part>_<cond>.jsonl and <out_dir>/eval_<part>_<cond>.json (metrics, frozen gate verdict,
selection score D, runner summary incl. memory). --determinism adds the frozen reverse-order re-run of 24 items (part of
the gate). --point scores a point-only diagnostic (B3): projected point inside the true mug mask, on visible items."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_p2_runner as RU  # noqa: E402
import scale001_p2_scorer as S  # noqa: E402


def point_hits(T, est):
    vis = [i for i, t in T.items() if t["vis"] == "visible"]
    hit = 0
    for i in vis:
        e = est.get(i) or {}
        if e.get("status") == "detected" and e.get("bbox"):
            m, _ = S.truth_mask(T[i])
            u, v = e["bbox"][0], e["bbox"][1]
            hit += bool(m[v, u])
    absent = [i for i, t in T.items() if t["vis"] == "absent" and t["task"] in S.ABSENT_TASKS]
    return {"visible_point_hit": S._rate(hit, len(vis)), "absent_rejection": S._rate(sum((est.get(i) or {}).get("status") != "detected" for i in absent), len(absent))}


def evaluate(provider, part, cond, out_dir, determinism=False, point=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    est_f = out / f"estimates_{part}_{cond}.jsonl"
    summ = RU.run(provider, part, cond, est_f)
    est = {e["item"]: e for e in map(json.loads, open(est_f))}
    T = S.truth(part)
    mask_contract = "mask" in ((summ.get("capabilities") or {}).get("outputs") or [])
    m, per = S.score(T, est, mask_contract)
    det = RU.determinism(provider, part, out) if determinism else None
    res = {"provider": str(provider), "provider_sha256": summ["provider_sha256"], "partition": part, "condition": cond, "runner": summ, "metrics": m,
           "selection_D": S.selection_D(m), "eligible": S.eligible(m), "determinism": det,
           "gate": S.gate(m, 0, det["ok"] if det else None) if cond == "rgbd" else None}
    if point:
        res["point_diagnostic"] = point_hits(T, est)
    (out / f"eval_{part}_{cond}.json").write_text(json.dumps(res, indent=1, default=str))
    (out / f"per_item_{part}_{cond}.json").write_text(json.dumps(per, default=str))
    c = m["criteria"]
    print(json.dumps({"partition": part, "condition": cond, **{k: c[k]["value"] for k in c}, "D": res["selection_D"], "verdict": (res["gate"] or {}).get("verdict"),
                      **({"point": res["point_diagnostic"]} if point else {})}, default=str))
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 4:
        evaluate(a[0], a[1], a[2], a[3], "--determinism" in a, "--point" in a)
    else:
        sys.exit(__doc__)
