#!/usr/bin/env python3
"""SCALE001-M3-P2 post-session pipeline (policy-venv; CPU; no model call), applying the FROZEN procedure:

  python scale001_p2_finalize.py select <session_dir>     every saved version scored on ACQUISITION (rgbd) ->
                                                          eligibility + selection D (frozen tie rule) -> selected version
                                                          frozen to docs/scale001/p2/session/ with its sha256
  python scale001_p2_finalize.py dev                      the frozen candidate on DEV once: rgbd + determinism (gate),
                                                          rgb / depth_noise / depth_edges / depth_holes (reported)
  python scale001_p2_finalize.py confirmation             ONLY if the dev verdict is PASS (refuses otherwise)
  python scale001_p2_finalize.py analyse <partition>      subgroup / scene / instance / distractor analysis from the
                                                          per-item records already written (no re-run)

Outputs: traces/scale001_p2/final/ (estimates, per-item) and docs/scale001/p2/session/ (selection, evaluations,
analysis copies)."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_p2_evaluate as EV  # noqa: E402
import scale001_p2_scorer as S  # noqa: E402

FINAL = ROOT / "traces/scale001_p2/final"
DOC = ROOT / "docs/scale001/p2/session"
REPORTED = ("rgb", "depth_noise", "depth_edges", "depth_holes")


def select(session):
    session = Path(session)
    syn = json.loads((session / "synthesis.json").read_text())
    rows = []
    for v in syn.get("lineage") or []:
        prog = session / "programs" / f"v{v['version']}.py"
        code = prog.read_text()
        assert hashlib.sha256(code.encode()).hexdigest() == v["sha256"], f"v{v['version']} changed after saving"
        row = {"version": v["version"], "sha256": v["sha256"], "note": v.get("note"), "turn": v.get("turn"), "static_ok": True}   # only statically valid code is ever saved
        if True:
            res = EV.evaluate(prog, "acquisition", "rgbd", FINAL / "acquisition" / f"v{v['version']}")
            c = res["metrics"]["criteria"]
            row.update(D=res["selection_D"], eligible=res["eligible"], **{k: c[k]["value"] for k in c}, recall_natural=res["metrics"]["reported"]["recall_natural"]["value"],
                       recall_challenge=res["metrics"]["reported"]["recall_challenge"]["value"], sandbox_peak_rss_mb=res["runner"]["sandbox_peak_rss_mb"])
        rows.append(row)
    el = [r for r in rows if r.get("eligible")]
    sel = None
    if el:
        best = min(r["D"] for r in el)
        tied = [r for r in el if r["D"] <= best + 0.01]
        sel = sorted(tied, key=lambda r: (-(r["visible_recall"] or 0), r["confident_wrong_rate"] if r["confident_wrong_rate"] is not None else 1.0, -r["version"]))[0]
    DOC.mkdir(parents=True, exist_ok=True)
    for v in syn.get("lineage") or []:
        shutil.copy(session / "programs" / f"v{v['version']}.py", DOC / f"v{v['version']}.py")
    out = {"rule": S.FROZEN["selection"], "versions": rows, "selected": sel and {"version": sel["version"], "sha256": sel["sha256"], "D": sel["D"]}}
    if sel:
        shutil.copy(session / "programs" / f"v{sel['version']}.py", DOC / "selected.py")
        assert hashlib.sha256((DOC / "selected.py").read_bytes()).hexdigest() == sel["sha256"]
    (DOC / "selection.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({"selected": out["selected"], "versions": [{k: r.get(k) for k in ("version", "D", "eligible", "visible_recall", "confident_wrong_rate")} for r in rows]}, default=str))


def _frozen_candidate():
    sel = json.loads((DOC / "selection.json").read_text())["selected"]
    if not sel:
        sys.exit("no eligible candidate was selected")
    p = DOC / "selected.py"
    if hashlib.sha256(p.read_bytes()).hexdigest() != sel["sha256"]:
        sys.exit("selected.py does not match the frozen selection hash")
    return p, sel


def evaluate_partition(part):
    p, sel = _frozen_candidate()
    done = DOC / f"eval_{part}_rgbd.json"
    if done.exists():
        sys.exit(f"{part} was already evaluated once; never repeated")
    if part == "confirmation":
        dv = json.loads((DOC / "eval_dev_rgbd.json").read_text())
        if (dv.get("gate") or {}).get("verdict") != "PASS":
            sys.exit(f"confirmation not permitted: dev verdict {(dv.get('gate') or {}).get('verdict')}")
    out = FINAL / part
    res = EV.evaluate(p, part, "rgbd", out, determinism=True)
    shutil.copy(out / f"eval_{part}_rgbd.json", done)
    shutil.copy(out / f"per_item_{part}_rgbd.json", DOC / f"per_item_{part}_rgbd.json")
    for c in REPORTED:
        EV.evaluate(p, part, c, out)
        shutil.copy(out / f"eval_{part}_{c}.json", DOC / f"eval_{part}_{c}.json")
    print(json.dumps({"partition": part, "verdict": res["gate"]["verdict"], "criteria": {k: (v["value"], v["status"]) for k, v in res["gate"]["criteria"].items()}}, default=str))


def _instances(part):
    """item -> mug model id (evaluation-only labels; P2 collections)."""
    m = {}
    for src, coll, inp, lab in S.roots(part):
        if src != "p2":
            continue
        for lf in lab.glob("label_*.jsonl"):
            tag = lf.stem[6:]
            for ln in open(lf):
                L = json.loads(ln)
                if L.get("mug_present"):
                    m[f"p2/{coll}/{tag}/s{L['step']:04d}"] = L["mug_model_id"]
    return m


def analyse(part):
    per = json.loads((DOC / f"per_item_{part}_rgbd.json").read_text())
    inst = _instances(part)

    def rate(rs):
        return {"recall": round(sum(r["outcome"] == "correct" for r in rs) / len(rs), 4) if rs else None, "n": len(rs), "scenes": len({r["scene"] for r in rs})}
    vis = {i: r for i, r in per.items() if r["vis"] == "visible"}
    out = {"partition": part}
    for d in ("natural", "challenge"):
        rs = [r for r in vis.values() if r["distribution"] == d]
        dets = [r for r in per.values() if r["distribution"] == d and r["kind"] == "detected"]
        out[f"{d}"] = {**rate(rs), "detections": len(dets), "wrong_object": sum(r.get("outcome") == "wrong_object" for r in dets),
                       "tipped": rate([r for r in rs if r["tipped"]]), "dark": rate([r for r in rs if r["stratum"] == "dark"]),
                       "absent_rejection": (lambda a: {"rejected": sum(r["kind"] != "detected" for r in a), "n": len(a)})([r for r in per.values() if r["distribution"] == d and r["vis"] == "absent" and r["task"] in S.ABSENT_TASKS])}
    out["a1_controlled_tipped"] = rate([r for i, r in vis.items() if "challenge_tipped" in i])
    out["tipped_outside_a1"] = rate([r for i, r in vis.items() if r["tipped"] and "challenge_tipped" not in i])
    out["by_appearance"] = {s: rate([r for r in vis.values() if r["stratum"] == s]) for s in ("dark", "dim", "bright")}
    out["by_instance"] = {str(k): rate([r for i, r in vis.items() if inst.get(i) == k]) for k in range(10)}
    out["carried"] = rate([r for r in vis.values() if r["carried"]])
    out["partial"] = rate([r for r in per.values() if r["vis"] == "partial"])
    sc = {}
    for r in vis.values():
        sc.setdefault(r["scene"], []).append(r["outcome"] == "correct")
    out["scenes"] = {"n": len(sc), "recall_below_0.5": sorted(s for s, v in sc.items() if sum(v) / len(v) < 0.5), "per_scene": {s: [sum(v), len(v)] for s, v in sorted(sc.items())}}
    wc = {}
    for r in per.values():
        if r.get("outcome") == "wrong_object":
            wc[f"{r['vis']}:{r.get('wrong_category')}"] = wc.get(f"{r['vis']}:{r.get('wrong_category')}", 0) + 1
    out["wrong_object_by_visibility_and_category"] = wc
    out["distractor_tasks"] = {t: (lambda a: {"detections": sum(r["kind"] == "detected" for r in a), "n": len(a)})([r for r in per.values() if r["task"] == t]) for t in S.DISTRACTOR_TASKS + S.ABSENT_TASKS}
    out["outcomes"] = {}
    for r in per.values():
        k = f"{r['vis']}:{r['outcome']}"
        out["outcomes"][k] = out["outcomes"].get(k, 0) + 1
    (DOC / f"analysis_{part}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("natural", "challenge", "a1_controlled_tipped", "tipped_outside_a1", "by_appearance", "carried", "partial", "distractor_tasks")}, indent=0))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "select":
        select(a[1])
    elif a in (["dev"], ["confirmation"]):
        evaluate_partition(a[0])
    elif len(a) == 2 and a[0] == "analyse":
        analyse(a[1])
    else:
        sys.exit(__doc__)
