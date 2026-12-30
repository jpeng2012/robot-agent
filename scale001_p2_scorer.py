#!/usr/bin/env python3
"""SCALE001-M3-P2 offline scorer for `detect_object_rgbd` providers (policy-venv; CPU; trusted host side only).
Definitions are frozen in docs/scale001/p2/frozen_p2.json ("scoring", "gate", "selection"); this module implements
them. Labels (segmentation, mug masks, poses, model ids) are read here and never enter a provider sandbox.

Items are head-camera images: "<src>/<collection>/<episode>/s<step>" with src p1 (P1 acquisition views), d1 (D1
acquisition views) or p2 (P2 compact recordings). truth(partition) -> {item: truth}; score(truth, estimates) ->
(metrics, per_item); gate(metrics) -> frozen gate verdict; selection_D(metrics) -> the frozen selection score;
feedback(metrics, per_item) -> what the acquisition agent may see (aggregates, outcome categories, IoU buckets)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_d1_events as EV  # noqa: E402
import scale001_p1_scorer as SC  # noqa: E402

OUT = Path("/home/user/workspace/robot_policy/external/scale001/out")
FROZEN = json.loads((ROOT / "docs/scale001/p2/frozen_p2.json").read_text())
P1F = json.loads((ROOT / "docs/scale001/p1/frozen_protocol.json").read_text())["visibility"]
RHO0 = P1F["rho0"]
CAM = "head_camera"
H, W = 240, 320
STRATA = {m: s for s, ms in FROZEN["data"]["strata"].items() for m in ms}
ABSENT_TASKS = ("stack_blocks_three", "turn_switch")
DISTRACTOR_TASKS = ("place_empty_cup", "stack_bowls_two")
STATUSES = ("detected", "not_found", "uncertain")
SOURCES = {"p1": (OUT / "p1/views/acquisition", OUT / "p1"), "d1": (OUT / "p1d1/views/d1_acquisition", OUT / "p1d1")}
PARTS = {"acquisition": ("p1", "d1", "acq_"), "dev": ("dev_",), "confirmation": ("confirmation_",)}


# ------------------------------------------------------------------ data roots and truth
def roots(part):
    """[(src, collection, inputs_dir, labels_dir)] of a partition."""
    out = []
    for pre in PARTS[part]:
        if pre in SOURCES:
            vroot, lroot = SOURCES[pre]
            out += [(pre, c.name, c, lroot / c.name / "labels") for c in sorted(vroot.iterdir()) if c.is_dir()]
        else:
            out += [("p2", c.name, c / "inputs", c / "labels") for c in sorted((OUT / "p2").glob(pre + "*")) if (c / "inputs").is_dir()]
    return out


def items(part):
    return [f"{src}/{coll}/{ep.name}/{f.stem}" for src, coll, inp, _ in roots(part) for ep in sorted(p for p in inp.iterdir() if p.is_dir()) for f in sorted(ep.glob("s*.npz"))]


def _scene(ep):
    task, rest = ep.split("_seed")
    return task, f"{task}|{int(rest.split('_ep')[0])}"


def _rows_p2(labels):
    rows = []
    for L in labels:
        r = {"step": L["step"], "g": np.asarray(L["gripper_measured"], float), "tcp": {a: np.asarray(L["tcp_pose"][a][:3], float) for a in ("left", "right")}, "present": bool(L["mug_present"])}
        if r["present"]:
            c, ax, _ = SC.mug_geometry(L["mug_pose"], L["mug_model_id"])
            r.update(c=c, upright=bool(abs(ax[2]) >= 0.5))
        rows.append(r)
    return rows


def truth(part):
    T = {}
    for src, coll, inp, lab in roots(part):
        for ep in sorted(p for p in inp.iterdir() if p.is_dir()):
            task, scene = _scene(ep.name)
            lf = lab / f"label_{ep.name}.jsonl"
            if not lf.exists():
                continue
            L = {json.loads(l)["step"]: json.loads(l) for l in open(lf)}
            ent = None
            if src == "p2":
                ent = {int(k): v["category"] for k, v in json.load(open(lab / f"entities_{ep.name}.json")).items()}
                rows = _rows_p2([L[s] for s in sorted(L)])
            else:
                rows = EV.load_episode(ep, lf)
            phase = EV.events(rows, {})[1] if rows and rows[0]["present"] else {}
            for f in sorted(ep.glob("s*.npz")):
                s = int(f.stem[1:])
                if s not in L:
                    continue
                row = L[s]
                present = bool(row.get("mug_present", True))
                t = {"item": f"{src}/{coll}/{ep.name}/{f.stem}", "src": src, "collection": coll, "scene": scene, "task": task, "present": present, "file": str(f),
                     "seg": str(lab / f"seg_{ep.name}" / f.name) if src == "p2" else None, "mask_file": None if src == "p2" else str(lab / f"mask_{ep.name}" / f.name),
                     "entities": ent, "distribution": "challenge" if "challenge" in coll else ("natural" if src == "p2" else "acquisition"), "phase": phase.get(s)}
                if present:
                    mid = row["mug_model_id"]
                    cen, axis, corners = SC.mug_geometry(row["mug_pose"], mid)
                    z = np.load(f)
                    px = row["head"]["mug_px"] if src == "p2" else row["cams"][CAM]["mug_px"]
                    hull = SC.hull_area(z[f"K_{CAM}"], z[f"E_{CAM}"], corners)
                    t.update(stratum=STRATA[mid], tipped=bool(abs(axis[2]) < 0.5), px=px,
                             vis=SC.visibility({"present": True, "px": {CAM: px}, "hull": {CAM: hull}}, RHO0, cams=(CAM,)))
                else:
                    t["vis"] = "absent"
                T[t["item"]] = t
    return T


def truth_mask(t):
    if t["src"] == "p2":
        seg = np.load(t["seg"])["seg"]
        mid = [k for k, v in t["entities"].items() if v == "mug"]
        return np.isin(seg, mid) if mid else np.zeros((H, W), bool), seg
    return np.unpackbits(np.load(t["mask_file"])[f"mug_{CAM}"])[:H * W].reshape(H, W).astype(bool), None


# ------------------------------------------------------------------ per item
def rle_decode(r):
    flat = np.zeros(H * W, bool)
    val, pos = bool(r[0]), 0
    for n in r[1:]:
        flat[pos:pos + n] = val
        pos += n
        val = not val
    return flat.reshape(H, W)


def _box_mask(b):
    m = np.zeros((H, W), bool)
    x0, y0, x1, y1 = b
    m[max(0, y0):min(H, y1 + 1), max(0, x0):min(W, x1 + 1)] = True
    return m


def _iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def _dilate(m, r=2):
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def parse(e, mask_contract):
    """(kind, region, box) with kind in detected | abstain | runner_error | malformed."""
    if e is None or e.get("error"):
        return "runner_error", None, None
    if e.get("status") not in STATUSES:
        return "malformed", None, None
    if e["status"] != "detected":
        return "abstain", None, None
    b = e.get("bbox")
    if not (isinstance(b, list) and len(b) == 4 and b[2] >= b[0] and b[3] >= b[1]):
        return "malformed", None, None
    if mask_contract:
        if e.get("mask_rle") is None:
            return "malformed", None, b
        return "detected", rle_decode(e["mask_rle"]), b
    return "detected", _box_mask(b), b


def score_item(t, e, mask_contract):
    kind, region, box = parse(e, mask_contract)
    r = {"kind": kind, "vis": t["vis"], "scene": t["scene"], "task": t["task"], "distribution": t["distribution"], "stratum": t.get("stratum"), "tipped": t.get("tipped"),
         "carried": t.get("phase") == "attached", "latency_s": (e or {}).get("latency_s"), "confidence": (e or {}).get("confidence")}
    if kind != "detected":
        r["outcome"] = {"abstain": "abstain", "runner_error": "runner_error", "malformed": "malformed"}[kind]
        return r
    tm, seg = truth_mask(t) if t["present"] else (np.zeros((H, W), bool), (np.load(t["seg"])["seg"] if t["src"] == "p2" else None))
    n = int(region.sum())
    on = float((region & _dilate(tm)).sum() / n) if n else 0.0
    if mask_contract:
        iou = _iou(region, tm)
    else:
        ys, xs = np.nonzero(tm)
        iou = _iou(region, _box_mask([xs.min(), ys.min(), xs.max(), ys.max()])) if len(xs) else 0.0
    r["iou"] = round(iou, 3)
    if on < 0.5:
        cat = "non_mug"
        if seg is not None and t["entities"] is not None:
            off = seg[region & ~_dilate(tm)]
            cats = [t["entities"].get(int(i), "scene") for i in off]
            cat = max(set(cats), key=cats.count) if cats else "scene"
        r["outcome"], r["wrong_category"] = "wrong_object", cat
    elif iou >= 0.5:
        r["outcome"] = "correct"
    else:
        r["outcome"] = "imprecise"
    return r


# ------------------------------------------------------------------ metrics, gate, selection, feedback
def _rate(num, den):
    return {"value": round(num / den, 4) if den else None, "num": num, "den": den}


def _scenes(rs):
    return len({r["scene"] for r in rs})


def score(T, est, mask_contract):
    per = {i: score_item(t, est.get(i), mask_contract) for i, t in T.items()}
    P = list(per.values())
    vis = [r for r in P if r["vis"] == "visible"]
    det_vis = [r for r in vis if r["kind"] == "detected"]
    absent = [r for r in P if r["vis"] == "absent" and r["task"] in ABSENT_TASKS]
    dets = [r for r in P if r["kind"] == "detected"]
    lat = [r["latency_s"] for r in P if r["latency_s"] is not None]
    ious = [r["iou"] for r in det_vis]
    m = {"items": len(P), "scenes": _scenes(P), "mask_contract": mask_contract,
         "criteria": {
             "visible_recall": {**_rate(sum(r["outcome"] == "correct" for r in vis), len(vis)), "scenes": _scenes(vis)},
             "absent_rejection": {**_rate(sum(r["kind"] != "detected" for r in absent), len(absent)), "scenes": _scenes(absent)},
             "correct_instance_localization": {**_rate(sum(r["outcome"] == "correct" for r in det_vis), len(det_vis)), "scenes": _scenes(det_vis)},
             "dark_recall": {**_rate(sum(r["outcome"] == "correct" for r in vis if r["stratum"] == "dark"), sum(r["stratum"] == "dark" for r in vis)), "scenes": _scenes([r for r in vis if r["stratum"] == "dark"])},
             "tipped_recall": {**_rate(sum(r["outcome"] == "correct" for r in vis if r["tipped"]), sum(bool(r["tipped"]) for r in vis)), "scenes": _scenes([r for r in vis if r["tipped"]])},
             "confident_wrong_rate": {**_rate(sum(r.get("outcome") == "wrong_object" for r in dets), len(dets)), "scenes": _scenes(dets)},
             "median_region_iou": {"value": round(float(np.median(ious)), 4) if ious else None, "den": len(ious), "scenes": _scenes(det_vis)},
             "latency_p95_s": {"value": round(float(np.percentile(lat, 95)), 4) if lat else None, "den": len(lat)},
             "runner_error_rate": _rate(sum(r["kind"] in ("runner_error", "malformed") for r in P), len(P)),
         }}
    rep = {}
    for name, sel in (("natural", lambda r: r["distribution"] in ("natural", "acquisition")), ("challenge", lambda r: r["distribution"] == "challenge"),
                      ("partial", None), ("carried", lambda r: r["carried"]), ("dim", lambda r: r["stratum"] == "dim"), ("bright", lambda r: r["stratum"] == "bright")):
        base = [r for r in P if r["vis"] == "partial"] if name == "partial" else [r for r in vis if sel(r)]
        rep[f"recall_{name}"] = {**_rate(sum(r["outcome"] == "correct" for r in base), len(base)), "scenes": _scenes(base)}
    wc = {}
    for r in dets:
        if r.get("outcome") == "wrong_object":
            wc[r["wrong_category"]] = wc.get(r["wrong_category"], 0) + 1
    rep["wrong_object_categories"] = wc
    for tk in DISTRACTOR_TASKS + ABSENT_TASKS:
        rs = [r for r in P if r["task"] == tk]
        rep[f"false_detection_{tk}"] = _rate(sum(r["kind"] == "detected" for r in rs), len(rs))
    sc = {}
    for r in vis:
        sc.setdefault(r["scene"], []).append(r["outcome"] == "correct")
    rep["scene_recall"] = {s: round(float(np.mean(v)), 3) for s, v in sorted(sc.items())}
    rep["scenes_failing"] = {"recall_below_0.5": sum(v < 0.5 for v in rep["scene_recall"].values()), "scenes": len(sc)}
    bins = [(0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)]
    cal, ece = {}, 0.0
    for lo, hi in bins:
        b = [r for r in dets if r["vis"] != "absent" and r["confidence"] is not None and lo <= r["confidence"] < hi]
        if b:
            acc = sum(r["outcome"] == "correct" for r in b) / len(b)
            conf = float(np.mean([r["confidence"] for r in b]))
            cal[f"{lo}-{min(hi, 1)}"] = {"n": len(b), "frac_correct": round(acc, 3), "mean_conf": round(conf, 3)}
            ece += len(b) * abs(acc - conf)
    nconf = sum(v["n"] for v in cal.values())
    rep["calibration"] = {"bins": cal, "ece": round(ece / nconf, 4) if nconf else None}
    m["reported"] = rep
    m["outcomes"] = {}
    for r in P:
        k = f"{r['vis']}:{r['outcome']}"
        m["outcomes"][k] = m["outcomes"].get(k, 0) + 1
    return m, per


def gate(m, privileged_violations=0, stateless_ok=None):
    G = FROZEN["gate"]
    out = {}
    for k, c in G["criteria"].items():
        if k == "privileged_violations":
            v = privileged_violations
        elif k == "stateless_determinism":
            v = stateless_ok
        else:
            v = m["criteria"][k]["value"]
        ok = None if v is None else (v >= c["value"] if c["op"] == ">=" else v <= c["value"] if c["op"] == "<=" else v == c["value"])
        a = G["adequacy"].get(k)
        adequate = True
        if a:
            adequate = (m["criteria"][k].get("scenes", 0) >= a["scenes"]) and ((m["criteria"][k].get("den") or 0) >= a["items"])
        out[k] = {"value": v, "ok": ok, "adequate": adequate, "status": "insufficiently evaluated" if not adequate else ("met" if ok else "not met")}
    if any(not v["adequate"] for v in out.values()):
        verdict = "NOT ESTABLISHED" if all(v["ok"] for v in out.values() if v["adequate"]) else "FAIL"
    else:
        verdict = "PASS" if all(v["ok"] for v in out.values()) else "FAIL"
    return {"verdict": verdict, "criteria": out}


def selection_D(m):
    C = FROZEN["gate"]["criteria"]
    d = 0.0
    for k in ("visible_recall", "absent_rejection", "correct_instance_localization", "dark_recall", "tipped_recall", "median_region_iou"):
        v = m["criteria"][k]["value"]
        d = max(d, 1.0 if v is None else max(0.0, (C[k]["value"] - v) / C[k]["value"]))
    v = m["criteria"]["confident_wrong_rate"]["value"]
    d = max(d, 0.0 if v is None else max(0.0, (v - 0.05) / 0.95))
    return round(d, 4)


def eligible(m, privileged_violations=0):
    c = m["criteria"]
    return (c["runner_error_rate"]["value"] or 0) <= 0.02 and (c["latency_p95_s"]["value"] or 0) <= 0.10 and privileged_violations == 0


def iou_bucket(x):
    return "<0.25" if x < 0.25 else "<0.5" if x < 0.5 else "<0.75" if x < 0.75 else ">=0.75"


def feedback(m, per, limit=150):
    """Acquisition-only feedback: aggregates, reported subgroups, outcome counts, and per item (problems first) its
    visibility class, outcome, wrong-object category and IoU bucket. No mask, box, coordinate or model id of the truth."""
    fb = {"criteria": m["criteria"], "selection_D": selection_D(m), "reported": {k: v for k, v in m["reported"].items() if k != "scene_recall"},
          "outcomes": m["outcomes"], "scene_recall_lowest": dict(sorted(m["reported"]["scene_recall"].items(), key=lambda kv: kv[1])[:8])}
    rows = []
    for i, r in per.items():
        if r["outcome"] == "correct" and r["vis"] == "visible":
            continue
        if r["vis"] in ("unobservable",) and r["outcome"] == "abstain":
            continue
        if r["vis"] == "absent" and r["outcome"] == "abstain":
            continue
        tags = [t for t, on in (("dark", r["stratum"] == "dark"), ("tipped", r["tipped"]), ("carried", r["carried"])) if on]
        rows.append((i, {"vis": r["vis"], "outcome": r["outcome"] + (":" + r["wrong_category"] if r.get("wrong_category") else ""), **({"iou": iou_bucket(r["iou"])} if "iou" in r else {}),
                         **({"tags": tags} if tags else {})}))
    order = {"wrong_object": 0, "abstain": 1, "imprecise": 2, "malformed": 3, "runner_error": 3, "correct": 4}
    rows.sort(key=lambda kv: (order.get(kv[1]["outcome"].split(":")[0], 5), kv[0]))
    fb["per_item_note"] = f"{len(rows)} items that are not (visible and correct) or (abstained when absent / unobservable); first {limit} listed, wrong objects first"
    fb["per_item"] = dict(rows[:limit])
    return fb


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "summary" and len(a) == 2:
        T = truth(a[1])
        from collections import Counter
        print(json.dumps({"items": len(T), "scenes": len({t["scene"] for t in T.values()}), "vis": Counter(t["vis"] for t in T.values()),
                          "visible_dark": sum(t["vis"] == "visible" and t.get("stratum") == "dark" for t in T.values()),
                          "visible_tipped": sum(t["vis"] == "visible" and bool(t.get("tipped")) for t in T.values())}, default=str))
    else:
        sys.exit(__doc__)
