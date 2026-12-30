#!/usr/bin/env python3
"""SCALE001-M10 C1 m10c1_comp2: TRUSTED research-only paired scorer (user turn 35 D). Uses simulator truth through the unchanged
m10_comp_score functions. Never imported by the runner; refuses to run before the run record exists, which is written after both
branches of the last pair ended. Definitions are frozen in docs/scale001/m10/c1/comp2/scoring_freeze.json.

  .venv/bin/python m10_comp2_score.py score"""
import hashlib
import json
import sys
import time
from pathlib import Path

import m10_comp_score as S

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/c1/comp2"
RUN = S.DATA / "runs/m10c1_comp2"
FREEZE = DOCS / "scoring_freeze.json"
SCORE_S = 900


def calibration(score):
    """Error against stated uncertainty over the predicted frames. Descriptive; separate from bias and repeatability, which score_version reports."""
    z = [(f["err"], f["sigma"]) for f in score["frames"].values() if f["kind"] == "axis" and f["sigma"]]
    if not z:
        return None
    return {"n": len(z), "stated_median_deg": S.med([s for _, s in z]), "rms_error_deg": round(S.rms([e for e, _ in z]), 4), "rms_error_over_stated": round(S.rms([e / s for e, s in z]), 4),
            "within_1": round(sum(e <= s for e, s in z) / len(z), 4), "within_2": round(sum(e <= 2 * s for e, s in z) / len(z), 4)}


def consistency(score):
    """Median and worst disagreement of a version's predictions, apart: a-b (nearly identical frames: weak) and a-c (two poses; the true axis moves at most 0.2 degree). Not accuracy."""
    out, fr = {}, score["frames"]
    for x, y in ("ab", "ac"):
        d = [S.angle(fr[f"{r}/{x}"]["pred"], fr[f"{r}/{y}"]["pred"]) for r in sorted({i.split("/")[0] for i in fr}) if fr[f"{r}/{x}"]["pred"] and fr[f"{r}/{y}"]["pred"]]
        out[f"{x}-{y}"] = {"pairs": len(d), "median_deg": S.rnd(S.med(d)), "worst_deg": S.rnd(max(d, default=None))}
    return out


def matched(e, v):
    """Did both branches get the same development opportunity? Descriptive; does not change an outcome."""
    keys = ("requests_accepted", "revisions", "reports_received", "agent_tests_received")
    return {"V_minus_E": {k: v["account"][k] - e["account"][k] for k in keys}, "dollar_stop": [b for b, r in (("E", e), ("V", v)) if r["budget_bound"]]}


def outcome(e, v):
    """One pair's primary outcome from the two branches' primary errors (None: that branch is invalid)."""
    if e is None or v is None:
        return "invalid"
    return "V" if S.better(v, e) else "E" if S.better(e, v) else "tie"


def decide(pairs):
    """pairs: three {"E": rms|None, "V": rms|None, "abstain": rms}. The frozen rule."""
    o = [outcome(p["E"], p["V"]) for p in pairs]
    useful = sum(p["V"] is not None and S.better(p["V"], p["abstain"]) for p in pairs)
    if len(o) != 3 or "invalid" in o:
        verdict = "incomplete: no conclusion"
    elif o.count("V") >= 2 and "E" not in o:
        verdict = "favours structured verification" if useful >= 2 else "no conclusion: V better than E but not better than always abstaining in 2 pairs"
    elif o.count("E") >= 2 and "V" not in o:
        verdict = "favours execution feedback only"
    else:
        verdict = "no difference shown"
    return {"verdict": verdict, "outcomes": o, "V_minus_E_deg": [None if x == "invalid" else round(p["V"] - p["E"], 4) for x, p in zip(o, pairs)], "V_better_than_always_abstain": f"{useful}/3",
            "not_claimed": "significance, generality, fresh confirmation, insertion improvement, robot safety"}


def score_run():
    import m10_comp as K
    import m10_comp_tools as T
    fz = json.loads(FREEZE.read_text())
    items = json.loads((S.DOCS / "withheld_manifest.json").read_text())["items"]
    bad = [k for k, p in (("scorer_sha256", Path(__file__)), ("base_scorer_sha256", ROOT / "m10_comp_score.py"), ("truth_sha256", S.TRUTH), ("withheld_manifest_sha256", S.DOCS / "withheld_manifest.json")) if fz[k] != S.sha(p)]
    bad += [e["file"] for e in items if S.sha(S.DATA / "withheld" / e["file"]) != e["sha256"]]
    if bad or not (RUN / "run_record.json").exists():
        sys.exit(f"not scored: {bad or 'the experiment has not ended'}")
    if (RUN / "score.json").exists():
        sys.exit("score.json exists; it is never rewritten")
    truth, tools, cache, rows = json.loads(S.TRUTH.read_text()), T.Tools(S.DATA / "withheld", items, K.HELPERS), {}, []

    t0 = time.time()

    def score(p, want, need=True):
        src = p.read_text()
        h = hashlib.sha256(src.encode()).hexdigest()
        assert h == want, p
        if not need and h not in cache and time.time() - t0 > SCORE_S:     # intermediate versions are secondary: skipped, and said so, once the time is used
            return "not scored: time limit"
        if h not in cache:
            cache[h] = S.score_version(dict(zip([e["id"] for e in items], tools.call(src, [e["id"] for e in items]))), truth)
            cache[h]["calibration"], cache[h]["consistency"] = calibration(cache[h]), consistency(cache[h])
        return cache[h]
    for p in json.loads((RUN / "run_record.json").read_text())["pairs"]:
        d, row = RUN / f"pair_{p['pair']}", {"pair": p["pair"], "E": None, "V": None, "versions": {}}
        if p["common_sha256"]:
            row["versions"]["common"] = score(d / "common/w1.py", p["common_sha256"])
        row["opportunity"] = matched(p["branches"]["E"], p["branches"]["V"]) if len(p["branches"]) == 2 else None
        for b in p["branches"]:
            rec = json.loads((d / b / "branch_record.json").read_text())
            for v in sorted(rec["versions"], key=lambda v: v["version"] != rec["final"]):
                s = score(d / b / f"{v['version']}.py", v["sha256"], v["version"] == rec["final"])
                row["versions"][f"{b}/{v['version']}"] = s
                if v["version"] == rec["final"]:
                    row[b] = s["primary_rms_deg"]
        rows.append(row)
    for r in rows:
        r["abstain"] = fz["baseline"]["always_abstain_rms_deg"]
    doc = {"decision": decide(rows), "pairs": rows, "scorer_sha256": S.sha(Path(__file__)), "evidence": "exploratory: the 6 withheld records were already scored in m10c1_comp1; not a fresh confirmation set"}
    (RUN / "score.json").write_text(json.dumps(doc, indent=1) + "\n")
    return doc["decision"]


if __name__ == "__main__":
    print(json.dumps(score_run(), indent=1) if sys.argv[1:] == ["score"] else __doc__)
