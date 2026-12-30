#!/usr/bin/env python3
"""SCALE001-M10 C1 m10c1_comp1: TRUSTED research-only scorer (user turn 33 C). Uses simulator truth. Never imported by the
runner, never mounted, and refuses to run until all three sessions have ended, so nothing it computes can reach an agent.
Definitions are frozen in docs/scale001/m10/c1/comp1/scoring_freeze.json (hash-bound to this file) before any paid session.

  <policy python> -B m10_comp_score.py truth     writes external/scale001/out/m10c1_comp/trusted/withheld_truth.json (once)
  .venv/bin/python m10_comp_score.py score       after the sessions: <run>/score.json"""
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/c1/comp1"
DATA = ROOT.parent / "external/scale001/out/m10c1_comp"
TRUTH, RUN = DATA / "trusted/withheld_truth.json", DATA / "runs/m10c1_comp1"
FREEZE = DOCS / "scoring_freeze.json"
VERSIONS, TIE_DEG, ACT_DEG, ACT_SWEEP = ("v0", "v1", "v2"), 0.05, 1.5, (1.0, 1.5, 2.0)
Z = [0.0, 0.0, 1.0]


# ------------------------------------------------------------------ 3-D orientation geometry
def unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def angle(a, b):
    """Degrees between two directions, exact near 0 and 180."""
    c = cross(a, b)
    return math.degrees(math.atan2(math.sqrt(dot(c, c)), dot(a, b)))


def rotate_by_minimal(p, target, v):
    """v after the smallest rotation that takes the unit vector p to target (Rodrigues)."""
    k, c = cross(p, target), dot(p, target)
    s = math.sqrt(dot(k, k))
    if s < 1e-12:
        if c > 0:
            return list(v)
        k = unit(cross(p, [1.0, 0.0, 0.0] if abs(p[0]) < 0.9 else [0.0, 1.0, 0.0]))
    else:
        k = [x / s for x in k]
    kv, kd = cross(k, v), dot(k, v)
    return [v[i] * c + kv[i] * s + k[i] * kd * (1 - c) for i in range(3)]


def residual_after_correction(predicted, true):
    """Tilt of the true axis from vertical after the wrist rotation that would make the PREDICTED axis vertical. It equals
    angle(predicted, true): a rotation preserves angles. Assumes a rigid grasp and a perfect rotation; says nothing about insertion."""
    return angle(rotate_by_minimal(predicted, Z, true), Z)


# ------------------------------------------------------------------ scoring (pure functions of outputs and truth)
def read_output(o):
    """One component result -> ("axis", unit vector, sigma|None) | ("abstain", None, None) | ("failed", reason, None)."""
    if "error" in o or not isinstance(o.get("out"), dict):
        return "failed", str(o.get("error", "the output is not a dict"))[:200], None
    v = o["out"].get("axis")
    if v is None:
        return "abstain", None, None
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    if not isinstance(v, list) or len(v) != 3 or not all(num(x) for x in v) or dot(v, v) < 1e-12:
        return "failed", "axis is not a finite 3-vector", None
    s = o["out"].get("sigma_deg")
    return "axis", unit(v), float(s) if num(s) and s > 0 else None


def rms(v):
    return math.sqrt(sum(x * x for x in v) / len(v)) if v else None


def med(v):
    v = sorted(v)
    return None if not v else (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2


def rnd(x):
    return round(x, 4) if isinstance(x, float) else {k: rnd(v) for k, v in x.items()} if isinstance(x, dict) else [rnd(v) for v in x] if isinstance(x, list) else x


def score_version(outputs, truth):
    """outputs: {frame id: component result}; truth: {frame id: {"true", "gripper"}}; ids are <record>/<a|b|c>."""
    fr = {}
    for i, t in truth.items():
        kind, v, s = read_output(outputs[i])
        base = angle(t["gripper"], t["true"])
        fr[i] = {"kind": kind, "pred": v if kind == "axis" else None, "sigma": s, "failure": v if kind == "failed" else None, "base": base, "err": residual_after_correction(v, t["true"]) if kind == "axis" else None,
                 "eff": residual_after_correction(v, t["true"]) if kind == "axis" else base, "inhand": angle(v, t["gripper"]) if kind == "axis" else 0.0, "do_nothing": angle(t["true"], Z)}
    recs = sorted({i.split("/")[0] for i in truth})
    per = {r: {k: rms([f[k] for i, f in fr.items() if i.startswith(r + "/")]) for k in ("eff", "base")} for r in recs}
    ax = [f for f in fr.values() if f["kind"] == "axis"]
    rep = [angle(fr[r + "/a"]["pred"], fr[r + "/b"]["pred"]) for r in recs if fr[r + "/a"]["pred"] and fr[r + "/b"]["pred"]]
    e2 = [[math.degrees(f["pred"][k] - truth[i]["true"][k]) for k in (0, 1)] for i, f in fr.items() if f["pred"]]
    bias = [sum(e[k] for e in e2) / len(e2) for k in (0, 1)] if e2 else None
    act = {}
    for th in ACT_SWEEP:
        want, got = {i: f["base"] > th for i, f in fr.items()}, {i: f["inhand"] > th for i, f in fr.items()}
        act[str(th)] = {"should": sum(want.values()), "fired": sum(got.values()), "false": sum(got[i] and not want[i] for i in fr), "missed": sum(want[i] and not got[i] for i in fr)}
    z = [f["err"] / f["sigma"] for f in ax if f["sigma"]]
    ben = {r: per[r]["base"] - per[r]["eff"] for r in recs}
    out = {"primary_rms_deg": rms([p["eff"] for p in per.values()]), "always_abstain_rms_deg": rms([p["base"] for p in per.values()]),
           "sensitivity": {"mean_deg": sum(p["eff"] for p in per.values()) / len(per), "median_deg": med([p["eff"] for p in per.values()]), "abstain_mean_deg": sum(p["base"] for p in per.values()) / len(per), "abstain_median_deg": med([p["base"] for p in per.values()])},
           "frame_level": {"n": len(fr), "predicted": len(ax), "abstained": sum(f["kind"] == "abstain" for f in fr.values()), "failed": sum(f["kind"] == "failed" for f in fr.values()), "coverage": len(ax) / len(fr),
                           "median_error_deg": med([f["err"] for f in ax]), "max_error_deg": max((f["err"] for f in ax), default=None),
                           "harmful_rate": sum(f["err"] > f["base"] + TIE_DEG for f in ax) / len(fr), "harmful_vs_no_motion_rate": sum(f["err"] > f["do_nothing"] + TIE_DEG for f in ax) / len(fr),
                           "activation": act, "two_sigma_coverage": sum(x <= 2 for x in z) / len(z) if z else None},
           "episode_level": {"n": len(recs), "effective_error_deg": {r: per[r]["eff"] for r in recs}, "gripper_error_deg": {r: per[r]["base"] for r in recs}, "correction_benefit_deg": ben,
                             "median_benefit_deg": med(list(ben.values())), "harmful_records": sum(b < -TIE_DEG for b in ben.values())},
           "repeatability": {"pairs": len(rep), "median_deg": med(rep), "max_deg": max(rep, default=None)},
           "bias": None if not bias else {"vector_deg": bias, "norm_deg": math.hypot(*bias), "scatter_rms_deg": rms([math.hypot(e[0] - bias[0], e[1] - bias[1]) for e in e2])},
           "frames": fr}
    return rnd(out)


def better(a, b):
    """a improves on b: lower primary error by more than the tie band."""
    return a < b - TIE_DEG


def consistency_class(old, new):
    """Did a change in same-state repeatability correspond to a change in accuracy? (descriptive)"""
    a, b = old["repeatability"], new["repeatability"]
    if a["median_deg"] is None or b["median_deg"] is None:
        return "not assessable (too few predictions)"
    con, acc = better(b["median_deg"], a["median_deg"]), better(new["primary_rms_deg"], old["primary_rms_deg"])
    if con and not acc:
        biased = bool(new["bias"] and new["bias"]["norm_deg"] > new["bias"]["scatter_rms_deg"])
        return "more consistent, not more accurate" + (": consistently biased (constant error larger than scatter)" if biased else "")
    return "more consistent and more accurate" if con else "more accurate, not more consistent" if acc else "neither"


def decide(sessions):
    """sessions: three {"valid", "sha": {v: hash}, "score": {v: score}}. The frozen retain rule."""
    rows = []
    for s in sessions:
        p = {v: s["score"][v]["primary_rms_deg"] for v in VERSIONS} if s["valid"] else None
        rows.append({"valid": s["valid"], "primary": p, "v2_improves_v1": bool(p and s["sha"]["v1"] != s["sha"]["v2"] and better(p["v2"], p["v1"])),
                     "v2_beats_always_abstain": bool(p and better(p["v2"], s["score"]["v2"]["always_abstain_rms_deg"])),
                     "v2_vs_v1_consistency": consistency_class(s["score"]["v1"], s["score"]["v2"]) if p else None,
                     "improved_by_abstaining": bool(p and better(p["v2"], p["v1"]) and s["score"]["v2"]["frame_level"]["coverage"] < s["score"]["v1"]["frame_level"]["coverage"] and not better(p["v2"], s["score"]["v2"]["always_abstain_rms_deg"]))})
    a, b = sum(r["v2_improves_v1"] for r in rows), sum(r["v2_beats_always_abstain"] for r in rows)
    return {"retain": len(rows) == 3 and a == 3 and b >= 2, "v2_improves_v1": f"{a}/3", "v2_beats_always_abstain": f"{b}/3", "complete": len(rows) == 3 and all(r["valid"] for r in rows), "sessions": rows,
            "not_claimed": "significance, causal isolation of verification feedback, insertion improvement, robot safety"}


# ------------------------------------------------------------------ truth and execution
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_truth():
    """Simulator truth of the 18 withheld frames: the peg's body z axis at the trajectory row whose joint angles match the frame."""
    import numpy as np
    if TRUTH.exists():
        sys.exit("the truth file exists; it is never rewritten")
    E = ROOT.parent / "external/scale001"
    runs = E / "m5/Contact-Harness/contact4/runs/diag_scale001_acquisition_practice/peg_insertion"
    WB, out = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]]), {}
    for it in json.loads((DOCS / "withheld_manifest.json").read_text())["items"]:
        s = it["source"]
        root = E / "out/m10c1" / s["collection"]
        k = [e["id"] for e in json.loads((root / "collection_report.json").read_text())["experiences"]].index(s["experience"])
        rd = Path(json.loads((root / "stage_raw.json").read_text())["benchmark_run_dirs"][k]).name
        st = next(x for x in json.loads((root / "experience" / s["experience"] / "record.json").read_text())["steps"] if x["observation"] == s["observation"])
        q = np.load(runs / rd / "trajectory.npz")["qpos"]
        d = np.abs(q[:, :7] - np.array(st["joint_angles"])).max(axis=1)
        i = int(d.argmin())
        assert d[i] < 0.01, (it["id"], d[i])
        w, x, y, z = q[i, 13:17]
        a, b, c = st["eef_pose"][3:6]
        R = lambda t, m: np.array(m(math.cos(t), math.sin(t)))
        Rw = WB @ R(c, lambda C, S: [[C, -S, 0], [S, C, 0], [0, 0, 1]]) @ R(b, lambda C, S: [[C, 0, S], [0, 1, 0], [-S, 0, C]]) @ R(a, lambda C, S: [[1, 0, 0], [0, C, -S], [0, S, C]])
        out[it["id"]] = {"true": unit([float(2 * (x * z + w * y)), float(2 * (y * z - w * x)), float(1 - 2 * (x * x + y * y))]), "gripper": unit([float(v) for v in -Rw[:, 2]]), "joint_match_rad": round(float(d[i]), 5)}
    TRUTH.parent.mkdir(parents=True, exist_ok=True)
    TRUTH.write_text(json.dumps(out, indent=1) + "\n")
    return {i: [round(angle(t["true"], t["gripper"]), 2), t["joint_match_rad"]] for i, t in out.items()}


def score_run():
    import m10_comp as K
    import m10_comp_tools as T
    fz = json.loads(FREEZE.read_text())
    bad = [k for k, p in (("scorer_sha256", Path(__file__)), ("truth_sha256", TRUTH), ("withheld_manifest_sha256", DOCS / "withheld_manifest.json")) if fz[k] != sha(p)]
    items = json.loads((DOCS / "withheld_manifest.json").read_text())["items"]
    bad += [e["file"] for e in items if sha(DATA / "withheld" / e["file"]) != e["sha256"]]
    recs = [RUN / f"session_{k}/session_record.json" for k in (1, 2, 3)]
    if bad or not (RUN / "run_record.json").exists() or not all(p.exists() for p in recs):
        sys.exit(f"not scored: {bad or 'the three sessions have not all ended'}")
    if (RUN / "score.json").exists():
        sys.exit("score.json exists; it is never rewritten")
    truth, tools, out = json.loads(TRUTH.read_text()), T.Tools(DATA / "withheld", items, K.HELPERS), []
    for p in recs:
        r = json.loads(p.read_text())
        s = {"valid": r["valid"], "sha": {v: f["sha256"] for v, f in r["frozen"].items()}, "score": {}}
        for v in s["sha"]:
            src = (p.parent / f"{v}.py").read_text()
            assert hashlib.sha256(src.encode()).hexdigest() == s["sha"][v]
            s["score"][v] = score_version(dict(zip([e["id"] for e in items], tools.call(src, [e["id"] for e in items]))), truth)
        out.append(s)
    doc = {"decision": decide(out), "sessions": out, "scorer_sha256": sha(Path(__file__)), "evidence": "6 independent records; the 18 frames and the 3 sessions on the same records are not independent samples"}
    (RUN / "score.json").write_text(json.dumps(doc, indent=1) + "\n")
    return doc["decision"]


if __name__ == "__main__":
    f = {"truth": build_truth, "score": score_run}.get((sys.argv[1:] or [""])[0])
    print(json.dumps(f(), indent=1) if f else __doc__)
