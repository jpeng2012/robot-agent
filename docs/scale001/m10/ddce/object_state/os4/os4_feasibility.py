"""OS4 localization feasibility on the six OS3 calibration scenes only (turn 136). CPU, policy interpreter:

  CUDA_VISIBLE_DEVICES= ../external/scale001/policy-venv/bin/python -B docs/scale001/m10/ddce/object_state/os4/os4_feasibility.py

Reads renders/cal of the OS3 run through the frozen os3_score.rows("cal") (never renders/eval). Trusted side: joins the answers
with the privileged door angles, and compares localizations with the diagnostic annotations. Writes feasibility.json and
localization.jpg next to this file. Nothing here is frozen, calibrated for deployment or a qualification result.

Parts:
  1. localization: hinge corner, bottom line and free-edge column of each localizer against the annotations
  2. downstream: the frozen OS3 scoring and decision (params_os3.json, unchanged) with each localizer's reference geometry,
     plus hybrids that isolate the free edge (structural hinge and line with the annotated free edge, and the reverse)
  3. sensitivity: annotated geometry with one component shifted by 1, 2, 4 px
  4. diagnostic best case: the best raw angle error over shifts of up to 4 px around the annotation (uses the truth; a floor
     of the hinge model and the new-edge score, not an estimator)"""
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "os3"))
sys.path.insert(0, str(HERE.parents[5]))
import os3_score as S  # noqa: E402  frozen, unchanged
import os4_localize as L  # noqa: E402
from os4_localize import G  # noqa: E402  frozen os3_geo, unchanged

P = {**G.FIXED, **json.loads((HERE.parent / "os3" / "params_os3.json").read_text())}
ANN = json.loads((HERE / "annotations.json").read_text())["scenes"]
METHODS = ["annotation", "os3_frozen", "structural_lsd", "structural_hough", "lowest_long_lsd", "lsd_line+ann_free", "ann_line+lsd_free"]


def prepare():
    """Per scene: start-frame inputs and, per valid angle row, the new-edge map (as in os3_geo.scores) and the truth."""
    data = S.rows("cal")
    assert {r["partition"] for r in data} == {"cal"} and sorted({r["env_seed"] for r in data}) == sorted(int(s) for s in ANN)
    scenes = {}
    for r in data:
        if r["role"] == "reference":
            _, img0, rob0 = S._inputs(r)
            scenes[r["env_seed"]] = {"model": str(r["model"]), "row": r["row"], "K": r["K"], "E": r["E"], "img0": img0, "rob0": rob0,
                                     "edges0": G.OS1.edges(img0), "frames": []}
    for r in data:
        if r["role"] != "angle" or not S.valid(r):
            continue
        sc = scenes[r["env_seed"]]
        _, img, rob = S._inputs(r)
        robd = cv2.dilate(rob.astype(np.uint8), np.ones((P["dilate_px"], P["dilate_px"]), np.uint8)).astype(bool)
        e0 = cv2.dilate(sc["edges0"], np.ones((5, 5), np.uint8))
        new = ((G.OS1.edges(img) > P["edge_min"]) & (e0 < P["edge_min"]) & ~robd).astype(np.float32)
        sc["frames"].append({"row": r["row"], "truth": float(r["truth"]["measured"]), "new": cv2.dilate(new, np.ones((3, 3), np.uint8)),
                             "robd": robd, "img": img, "rob": rob})
    return scenes


def scores(ref, K, f):
    """os3_geo.scores with the new-edge map computed once per frame (same arithmetic; checked against it in main)."""
    shape, out = f["new"].shape, []
    for th in G.THETAS:
        uv = np.round(G.project(ref, K, th, P["n_points"])).astype(int)
        ins = (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0])
        valid = ins.copy()
        valid[ins] = ~f["robd"][uv[ins, 1], uv[ins, 0]]
        out.append(float(f["new"][uv[valid, 1], uv[valid, 0]].mean()) if valid.mean() >= P["valid_min"] else np.nan)
    return np.array(out)


def run(ref, sc):
    """Per valid angle row: truth, raw argmax angle, frozen decision. ref None -> not_found for every row."""
    out = []
    for f in sc["frames"]:
        if ref is None:
            out.append({"row": f["row"], "truth": f["truth"], "raw": None, "answer": None, "reason": "not_found"})
            continue
        s = scores(ref, sc["K"], f)
        raw = None if np.all(np.isnan(s)) else float(G.THETAS[int(np.nanargmax(s))])
        if raw is not None and float(np.nanmax(s)) < P["tau"]:
            raw = 0.0                                              # the frozen rule: below tau means closed
        d = G.decide(None, {}, s, P)
        v = d["value"]
        out.append({"row": f["row"], "truth": f["truth"], "raw": raw, "answer": None if v is None else v["angle_rad"], "reason": d["reason"]})
    return out


def summary(rows):
    n = len(rows)
    ans = [r for r in rows if r["answer"] is not None]
    raw = [r for r in rows if r["raw"] is not None]
    cls_ok = [G.label(r["answer"]) == G.label(r["truth"]) for r in ans]
    return {"n": n, "coverage": round(len(ans) / n, 3) if n else None,
            "class_acc_answered": round(float(np.mean(cls_ok)), 3) if ans else None,
            "mae_answered": round(float(np.mean([abs(r["answer"] - r["truth"]) for r in ans])), 3) if ans else None,
            "mae_raw": round(float(np.mean([abs(r["raw"] - r["truth"]) for r in raw])), 3) if raw else None,
            "signed_raw": round(float(np.mean([r["raw"] - r["truth"] for r in raw])), 3) if raw else None,
            "false_open": sum(G.label(r["truth"]) != "open_enough" and r["answer"] is not None and G.label(r["answer"]) == "open_enough" for r in rows),
            "abstain": {k: sum(r["reason"] == k for r in rows) for k in ("not_found", "uncertain") if any(r["reason"] == k for r in rows)}}


def geometry(sc, seed):
    """Each localizer's pixel geometry (hinge, free, front_h, line) or None; the annotation is the diagnostic reference."""
    a = ANN[str(seed)]
    ann = {"hinge": tuple(a["hinge"]), "free": tuple(a["free"]), "front_h": a["hinge"][1] - a["front_top_y"], "line": (0.0, a["hinge"][1])}
    img0, K, E = sc["img0"], sc["K"], sc["E"]
    g = {"annotation": ann, "os3_frozen": L.os3(img0, K, E, sc["rob0"]), "structural_lsd": L.structural(img0, K, E, "lsd"),
         "structural_hough": L.structural(img0, K, E, "hough"), "lowest_long_lsd": L.lowest_long(img0, K, E, "lsd")}
    st = g["structural_lsd"]
    if st is not None:
        fa = ann["free"][0]
        g["lsd_line+ann_free"] = {**st, "free": (fa, st["line"][0] * fa + st["line"][1])}
        fx = st["free"][0]
        g["ann_line+lsd_free"] = {**ann, "free": (fx, ann["hinge"][1])}
    else:
        g["lsd_line+ann_free"] = g["ann_line+lsd_free"] = None
    return g


def ref_of(geo, sc):
    if geo is None:
        return None
    if "ref" in geo:                                               # the frozen OS3 reference dict itself
        return geo["ref"]
    return L.build(sc["K"], sc["E"], geo["hinge"], geo["free"], geo["front_h"], sc["edges0"])


def loc_errors(geo, a):
    if geo is None:
        return None
    (hx, hy), (fx, fy) = geo["hinge"], geo["free"]
    ah, af = a["hinge"], a["free"]
    line_y = lambda x: geo["line"][0] * x + geo["line"][1]  # noqa: E731
    return {"hinge_dx": round(hx - ah[0], 1), "hinge_dy": round(hy - ah[1], 1), "free_dx": round(fx - af[0], 1),
            "bottom_dy_at_hinge": round(line_y(ah[0]) - ah[1], 1), "bottom_dy_at_free": round(line_y(af[0]) - af[1], 1),
            "hinge_px": [round(hx, 1), round(hy, 1)], "free_px": [round(fx, 1), round(fy, 1)]}


def shifted(ann, part, d):
    h, f = list(ann["hinge"]), list(ann["free"])
    if part == "hinge_x":
        h[0] += d
    elif part == "free_x":
        f[0] += d
    elif part == "bottom_y":
        h[1] += d
        f[1] += d
    elif part == "front_h":
        return {**ann, "front_h": ann["front_h"] * (1 + d / 10)}
    return {**ann, "hinge": tuple(h), "free": tuple(f)}


def figure(scenes, geos, path):
    tiles = []
    for seed, sc in scenes.items():
        im = cv2.resize(sc["img0"][0:110, 60:240], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)

        def pt(x, y):
            return int(round((x - 60) * 2)), int(round(y * 2))
        for name, col in (("annotation", (0, 200, 0)), ("os3_frozen", (255, 80, 0)), ("structural_lsd", (0, 0, 255))):
            g = geos[seed][name]
            if g is None:
                continue
            a, b = g["line"]
            cv2.line(im, pt(60, a * 60 + b), pt(240, a * 240 + b), col, 1)
            cv2.circle(im, pt(*g["hinge"]), 4, col, 1)
            cv2.drawMarker(im, pt(*g["free"]), col, cv2.MARKER_TILTED_CROSS, 9, 1)
        cv2.putText(im, f"{seed} ({sc['model']})", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        tiles.append(im)
    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    leg = np.full((22, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(leg, "green annotation (diagnostic)   blue OS3 frozen   red structural LSD   o hinge corner   x free edge   line bottom",
                (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.imwrite(str(path), np.vstack([grid, leg]), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    scenes = prepare()
    # the cached scoring equals os3_geo.scores (one frame per scene, frozen OS3 reference where it exists, else annotation)
    for seed, sc in scenes.items():
        geo = L.os3(sc["img0"], sc["K"], sc["E"], sc["rob0"]) or {**geometry(sc, seed)["annotation"]}
        ref, f = ref_of(geo, sc), sc["frames"][6]
        a, b = scores(ref, sc["K"], f), G.scores(ref, f["img"], sc["K"], f["rob"], P)
        assert np.allclose(a, b, equal_nan=True), seed
    geos = {seed: geometry(sc, seed) for seed, sc in scenes.items()}
    out = {"scenes": {str(s): {"model": sc["model"], "ref_row": sc["row"], "n_angle_rows": len(sc["frames"])} for s, sc in scenes.items()},
           "params": {k: P[k] for k in ("tau", "rho", "margin", "band", "seg")}, "localization": {}, "downstream": {}, "per_row": {}}
    for m in METHODS:
        out["localization"][m] = {str(s): loc_errors(geos[s][m], ANN[str(s)]) for s in scenes}
    out["localization"]["free_edge_segment_rule"] = {}
    for s, sc in scenes.items():
        st = geos[s]["structural_lsd"]
        fx = L.free_edge_segment(sc["img0"], st) if st is not None else None
        out["localization"]["free_edge_segment_rule"][str(s)] = None if fx is None else {"free_dx": round(fx[0] - ANN[str(s)]["free"][0], 1), "free_px": [round(fx[0], 1), round(fx[1], 1)]}
    for m in METHODS:
        rows = {s: run(ref_of(geos[s][m], sc), sc) for s, sc in scenes.items()}
        out["per_row"][m] = {str(s): v for s, v in rows.items()}
        allr = [x for v in rows.values() for x in v]
        out["downstream"][m] = {"all": summary(allr), **{f"model_{k}": summary([x for s, v in rows.items() if scenes[s]["model"] == k for x in v]) for k in ("7167", "7310")},
                                "per_scene": {str(s): summary(v) for s, v in rows.items()}}
    sens = {}
    for part in ("hinge_x", "free_x", "bottom_y", "front_h"):
        for d in (-4, -2, -1, 1, 2, 4):
            rows = {s: run(ref_of(shifted(geos[s]["annotation"], part, d), sc), sc) for s, sc in scenes.items()}
            sens[f"{part}{d:+d}"] = {"all": summary([x for v in rows.values() for x in v]),
                                     **{f"model_{k}": summary([x for s, v in rows.items() if scenes[s]["model"] == k for x in v]) for k in ("7167", "7310")}}
    out["sensitivity"] = sens
    best = {}
    for s, sc in scenes.items():
        ann, cand = geos[s]["annotation"], []
        for dh, df, dy in itertools.product(range(-4, 5, 2), range(-4, 5), range(-4, 5, 2)):
            g = shifted(shifted(shifted(ann, "hinge_x", dh), "free_x", df), "bottom_y", dy)
            sm = summary(run(ref_of(g, sc), sc))
            cand.append((sm["mae_raw"] if sm["mae_raw"] is not None else 9, dh, df, dy, sm))
        c = min(cand, key=lambda c: c[0])
        best[str(s)] = {"shift_hinge_x": c[1], "shift_free_x": c[2], "shift_bottom_y": c[3], **c[4]}
    out["diagnostic_best_within_4px"] = best
    (HERE / "feasibility.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    figure(scenes, geos, HERE / "localization.jpg")
    for m in METHODS:
        print(m, json.dumps(out["downstream"][m]["all"]))
    return out


if __name__ == "__main__":
    main()
