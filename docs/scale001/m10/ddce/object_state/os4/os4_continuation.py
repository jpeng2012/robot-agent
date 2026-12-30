"""OS4 continuation (turn 137): layout-aware free edge (E1), hinge-axis model diagnosis (E2) and the combined evaluation, on the
six OS3 calibration scenes only. CPU, policy interpreter:

  CUDA_VISIBLE_DEVICES= ../external/scale001/policy-venv/bin/python -B docs/scale001/m10/ddce/object_state/os4/os4_continuation.py

Reads renders/cal of the OS3 run through os4_feasibility.prepare (the frozen os3_score.rows("cal"); never renders/eval). Trusted
side: it joins answers with the privileged door angles and builds two DIAGNOSTIC references, neither of which is an estimator input:
  manual  annotations.json (turn 136)
  seam    manual hinge corner and bottom line, free edge = the door-panel seam measured from the change between the start frame and
          the three most open frames of the same scene (the first column, from the right silhouette inward, whose projected
          vertical changed by >= SEAM_CHANGE grey levels; +0.5 px). It uses query frames at known open angles: trusted side only.
Scoring and decision are the frozen OS3 ones (params_os3.json, os3_geo.decide, os3_score.metrics), unchanged. The corrected angle
model (os4_hinge.build_offset) has two shared parameters fitted by grid search on calibration rows; leave-one-scene-out refits
show the overfitting. Writes continuation.json, e1_free_edge.jpg and e2_model.jpg next to this file. Nothing here is frozen,
qualified or evidence of generalization."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import os4_feasibility as F  # noqa: E402  (imports the frozen os3_score and os3_geo unchanged)
import os4_hinge as Hh  # noqa: E402
import os4_localize as L  # noqa: E402
from os4_feasibility import S, G, P  # noqa: E402

ALPHAS = np.round(np.arange(-0.3, 0.3001, 0.025), 3)
BETAS = np.round(np.arange(-0.2, 0.2001, 0.025), 3)
SEAM_CHANGE = 15.0
MODELS = ("7167", "7310")
GATES = {"free_edge_px_max": 1.0, "false_open_rate_max": 0.05, "bias_7310_abs_max": 0.05}


def seam(sc, ann, st):
    """Diagnostic door-panel seam on the annotated bottom line (trusted side: uses the three most open query frames)."""
    g0 = cv2.cvtColor(sc["img0"], cv2.COLOR_BGR2GRAY).astype(float)
    opened = [cv2.cvtColor(f["img"], cv2.COLOR_BGR2GRAY).astype(float) for f in sorted(sc["frames"], key=lambda f: f["truth"])[-3:]]
    y, fh = ann["hinge"][1], ann["front_h"]
    xr = L._at_y(st["sil"][1], min(y, st["sil"][1][3]))
    for c in range(int(np.floor(xr)) - L.SIL_GAP, int(ann["hinge"][0]), -1):
        uv = np.round(L.vertical_px(sc["K"], sc["E"], (c, y), 0.3 * fh, 0.7 * fh, 12)).astype(int)
        ch = np.median([np.median(np.abs(g1[uv[:, 1], uv[:, 0]] - g0[uv[:, 1], uv[:, 0]])) for g1 in opened])
        if ch >= SEAM_CHANGE:
            return c + 0.5
    return None


def ref_of(geo, sc, alpha=0.0, beta=0.0):
    if geo is None:
        return None
    if "ref" in geo:                                     # the frozen OS3 reference dict itself (original model only)
        assert alpha == 0.0 and beta == 0.0
        return geo["ref"]
    return Hh.build_offset(sc["K"], sc["E"], geo["hinge"], geo["free"], geo["front_h"], alpha, beta, sc["edges0"])


def run(geo, sc, alpha=0.0, beta=0.0):
    """Per valid angle row: truth, raw angle (argmax; below tau -> 0 as in the frozen rule) and the frozen decision."""
    ref, out = ref_of(geo, sc, alpha, beta), []
    for f in sc["frames"]:
        if ref is None:
            out.append({"row": f["row"], "truth": f["truth"], "raw": None,
                        "result": {"value": None, "reliability": "no_answer", "reason": "not_found", "evidence": {}}})
            continue
        s = Hh.scores_fast(ref, sc["K"], f["new"], f["robd"], P["n_points"], P["valid_min"])
        raw = None
        if not np.all(np.isnan(s)):
            i = int(np.nanargmax(s))
            raw = 0.0 if s[i] < P["tau"] else float(G.THETAS[i])
        out.append({"row": f["row"], "truth": f["truth"], "raw": raw, "result": G.decide(None, {}, s, P)})
    return out


def _bias(rows, lo=-1.0, hi=9.0):
    e = [r["raw"] - r["truth"] for r in rows if r["raw"] is not None and lo <= r["truth"] < hi]
    return {"n": len(e), "bias": round(float(np.mean(e)), 3) if e else None, "mae": round(float(np.mean(np.abs(e))), 3) if e else None}


def report(rows):
    """The frozen os3_score.metrics on these rows, plus raw-angle bias and failure categories."""
    m = S.metrics([(None, r["truth"], r["result"]) for r in rows])
    ans = [r for r in rows if r["result"]["value"] is not None]
    notopen = [r for r in rows if G.label(r["truth"]) != "open_enough"]
    fo = [r for r in notopen if r["result"]["value"] is not None and r["result"]["value"]["quantity"] == "open_enough"]
    wrong = [r for r in ans if r["result"]["value"]["quantity"] != G.label(r["truth"])]
    return {"n": m["n"], "coverage": round(m["coverage"], 3),
            "class_acc_answered": round(sum(r["result"]["value"]["quantity"] == G.label(r["truth"]) for r in ans) / len(ans), 3) if ans else None,
            "balanced_acc_answered": None if m["balanced_accuracy_answered"] is None else round(m["balanced_accuracy_answered"], 3),
            "false_open": {"count": len(fo), "of_not_open": len(notopen), "rate": round(len(fo) / len(notopen), 3) if notopen else None,
                           "answered_not_open": sum(r["result"]["value"] is not None for r in notopen),
                           "rows": [{"row": r["row"], "truth": r["truth"], "answer": r["result"]["value"]["angle_rad"]} for r in fo]},
            "mae_answered": None if m["mae_rad"] is None else round(m["mae_rad"], 3),
            "raw": _bias(rows), "raw_small_0_0.15": _bias(rows, 1e-6, 0.15), "raw_observable_0.15_0.93": _bias(rows, 0.15, 0.93),
            "raw_open_0.93": _bias(rows, 0.93), "abstentions": m["abstentions"],
            "wrong_class_answered": {"small_angle_0_0.15": sum(0 < r["truth"] < 0.15 for r in wrong), "other": sum(not 0 < r["truth"] < 0.15 for r in wrong)},
            "frozen_os3_gates_on_calibration_rows": m["gates"]}


def evaluate(rows_by_scene, scs):
    allr = [x for v in rows_by_scene.values() for x in v]
    return {"all": report(allr), **{f"model_{k}": report([x for s, v in rows_by_scene.items() if scs[s]["model"] == k for x in v]) for k in MODELS},
            "per_scene": {str(s): report(v) for s, v in rows_by_scene.items()}}


def fit(raw_tab, seeds):
    """Shared (alpha, beta): least raw MAE over the valid rows of these scenes; ties -> the smaller offset."""
    def mae(a, b):
        e = [abs(r - t) for s in seeds for t, r in raw_tab[(s, a, b)] if r is not None]
        return float(np.mean(e))
    return min(((round(mae(a, b), 4), abs(a) + abs(b), float(a), float(b)) for a in ALPHAS for b in BETAS))


def free_errors(x, refs):
    return None if x is None else {k: round(x - v, 2) for k, v in refs.items()}


def figure_e1(scs, geos, path):
    tiles = []
    for s, sc in scs.items():
        g = geos[s]
        x0 = int(g["seam"]["free"][0]) - 30
        y0, y1 = int(F.ANN[str(s)]["front_top_y"]) - 4, int(g["seam"]["hinge"][1]) + 8
        im = cv2.resize(sc["img0"][y0:y1, x0:x0 + 50], None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
        for name, col, dx in (("seam", (0, 200, 0), 0), ("manual", (255, 200, 0), 1), ("band", (255, 0, 0), 2), ("layout", (0, 0, 255), 3)):
            geo = g[name]
            if geo is None:
                continue
            x, y = geo["free"]
            cv2.line(im, (int(round((x - x0) * 6)), int(round((y - y0) * 6)) - 12 * dx), (int(round((x - x0) * 6)), int(round((y - y0) * 6)) - 12 * dx - 40), col, 2)
        cv2.putText(im, f"{s} ({sc['model']})", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        tiles.append(im)
    h = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.full((h - t.shape[0], t.shape[1], 3), 255, np.uint8)]) for t in tiles]
    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    leg = np.full((24, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(leg, "free edge on the bottom line: green seam (diagnostic)  cyan manual (diagnostic)  blue band rule  red layout rule",
                (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.imwrite(str(path), np.vstack([grid, leg]), [cv2.IMWRITE_JPEG_QUALITY, 80])


def figure_e2(scs, geos, ab, path):
    tiles = []
    for s in (15006, 15002):
        sc = scs[s]
        refs = {"orig": ref_of(geos[s]["seam"], sc), "corr": ref_of(geos[s]["seam"], sc, *ab)}
        for f in sorted(sc["frames"], key=lambda f: f["truth"]):
            if f["truth"] not in (0.08, 0.3, 0.5, 0.7):
                continue
            im = f["img"].copy()
            im[f["new"] > 0] = (im[f["new"] > 0] * 0.4 + np.array([0, 255, 255]) * 0.6).astype(np.uint8)
            lab = []
            for k, col in (("orig", (0, 0, 255)), ("corr", (0, 160, 0))):
                uv = G.project(refs[k], sc["K"], f["truth"], 12)
                cv2.polylines(im, [np.round(uv).astype(np.int32)], False, col, 1)
                sv = Hh.scores_fast(refs[k], sc["K"], f["new"], f["robd"], P["n_points"], P["valid_min"])
                lab.append(f"{k} {G.THETAS[int(np.nanargmax(sv))]:.2f}")
            cx = int(np.round(G.project(refs["orig"], sc["K"], f["truth"], 2)[0, 0]))
            im = cv2.resize(im[15:105, max(0, cx - 70):cx + 40], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
            im = cv2.copyMakeBorder(im, 0, 0, 0, 330 - im.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) if im.shape[1] < 330 else im[:, :330]
            cv2.putText(im, f"{s} ({sc['model']}) true {f['truth']:.2f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
            cv2.putText(im, "argmax " + "  ".join(lab), (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
            tiles.append(im)
    grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])])
    leg = np.full((24, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(leg, f"seam reference geometry; segment at the TRUE angle: red original axis, green offset axis (alpha {ab[0]}, beta {ab[1]}); yellow new edges",
                (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.imwrite(str(path), np.vstack([grid, leg]), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    scs = F.prepare()
    seeds = list(scs)
    for s, sc in scs.items():                            # the vectorized score equals the cached frozen arithmetic (os4_feasibility.scores)
        ann = F.geometry(sc, s)["annotation"]
        for ab in ((0.0, 0.0), (0.1, -0.05)):
            ref = ref_of(ann, sc, *ab)
            for f in sc["frames"]:
                assert np.array_equal(Hh.scores_fast(ref, sc["K"], f["new"], f["robd"], P["n_points"], P["valid_min"]), F.scores(ref, sc["K"], f), equal_nan=True)

    geos = {}
    for s, sc in scs.items():
        img0, K, E = sc["img0"], sc["K"], sc["E"]
        manual = F.geometry(sc, s)["annotation"]
        band = L.structural(img0, K, E, "lsd")
        x = seam(sc, manual, band)
        geos[s] = {"manual": manual, "seam": {**manual, "free": (x, manual["hinge"][1])}, "os3_frozen": L.os3(img0, K, E, sc["rob0"]),
                   "band": band, "layout": L.structural_layout(img0, K, E, "lsd")}
    out = {"scenes": {str(s): {"model": sc["model"], "n_angle_rows": len(sc["frames"])} for s, sc in scs.items()},
           "params": {k: P[k] for k in ("tau", "rho", "margin", "band", "seg")}, "grid": {"alpha": ALPHAS.tolist(), "beta": BETAS.tolist()},
           "layout_rule": {"prior": L.LAYOUT, "G_MIN": L.G_MIN, "CONT_MIN": L.CONT_MIN, "SIL_GAP": L.SIL_GAP, "N_UP": L.N_UP}, "gates": GATES}

    # E1: free-edge localization against both diagnostic references (bottom-line x, px; signed = localizer - reference)
    e1 = {}
    for s, sc in scs.items():
        g = geos[s]
        refs = {"seam": g["seam"]["free"][0], "manual": g["manual"]["free"][0]}
        seg = L.free_edge_segment(sc["img0"], g["band"]) if g["band"] is not None else None
        e1[str(s)] = {"model": sc["model"], "seam_px": refs["seam"], "manual_px": refs["manual"], "manual_minus_seam": round(refs["manual"] - refs["seam"], 2),
                      "layout": free_errors(g["layout"]["free"][0] if g["layout"] else None, refs), "band": free_errors(g["band"]["free"][0] if g["band"] else None, refs),
                      "segment": free_errors(seg[0] if seg else None, refs), "os3_frozen": free_errors(g["os3_frozen"]["free"][0] if g["os3_frozen"] else None, refs),
                      "layout_px": None if g["layout"] is None else round(g["layout"]["free"][0], 2),
                      "hinge_dx_vs_manual": round(g["band"]["hinge"][0] - g["manual"]["hinge"][0], 2), "bottom_dy_vs_manual": round(g["band"]["hinge"][1] - g["manual"]["hinge"][1], 2)}
    out["E1_free_edge"] = e1

    # E2: shared axis offset, fitted on each diagnostic reference; leave-one-scene-out; per-model fits (diagnostic only)
    e2 = {}
    for refname in ("seam", "manual"):
        tab, rows = {}, {}
        for s, sc in scs.items():
            for a in ALPHAS:
                for b in BETAS:
                    rr = run(geos[s][refname], sc, float(a), float(b))
                    tab[(s, a, b)] = [(r["truth"], r["raw"]) for r in rr]
                    rows[(s, a, b)] = rr
        best = fit(tab, seeds)
        ab = (best[2], best[3])
        loso = {}
        for s in seeds:
            bl = fit(tab, [x for x in seeds if x != s])
            loso[str(s)] = {"fit_alpha_beta": [bl[2], bl[3]], "held_out_corrected": _bias(rows[(s, bl[2], bl[3])]), "held_out_original": _bias(rows[(s, 0.0, 0.0)])}
        per_model = {}
        for m in MODELS:
            ms = [s for s in seeds if scs[s]["model"] == m]
            bm = fit(tab, ms)
            per_model[m] = {"fit_alpha_beta": [bm[2], bm[3]], "own": _bias([x for s in ms for x in rows[(s, bm[2], bm[3])]]),
                            "with_shared": _bias([x for s in ms for x in rows[(s, *ab)]]), "with_original": _bias([x for s in ms for x in rows[(s, 0.0, 0.0)]]),
                            "other_model_with_this_fit": _bias([x for s in seeds if scs[s]["model"] != m for x in rows[(s, bm[2], bm[3])]])}
        split = {}
        for name, (a, b) in (("original", (0.0, 0.0)), ("shared", ab), *((f"own_{m}", tuple(per_model[m]["fit_alpha_beta"])) for m in MODELS)):
            split[name] = {"alpha_beta": [a, b], **{m: {"all": _bias([x for s in seeds if scs[s]["model"] == m for x in rows[(s, a, b)]]),
                                                         "small_0_0.15": _bias([x for s in seeds if scs[s]["model"] == m for x in rows[(s, a, b)]], 1e-6, 0.15),
                                                         "observable_0.15_0.93": _bias([x for s in seeds if scs[s]["model"] == m for x in rows[(s, a, b)]], 0.15, 0.93),
                                                         "open_0.93": _bias([x for s in seeds if scs[s]["model"] == m for x in rows[(s, a, b)]], 0.93)} for m in MODELS}}
        line = {f"{a:+.3f}": _bias([x for s in seeds for x in rows[(s, a, ab[1])]]) for a in ALPHAS}
        e2[refname] = {"fit_alpha_beta": list(ab), "fit_raw_mae": best[0], "original_raw": _bias([x for s in seeds for x in rows[(s, 0.0, 0.0)]]),
                       "loso": loso, "per_model_diagnostic": per_model, "bias_by_range": split, "alpha_line_at_fitted_beta": line,
                       "beta_line_at_alpha0": {f"{b:+.3f}": _bias([x for s in seeds for x in rows[(s, 0.0, b)]]) for b in BETAS}}
        if refname == "seam":
            seam_ab, seam_loso = ab, {s: tuple(loso[str(s)]["fit_alpha_beta"]) for s in seeds}
    out["E2_hinge_model"] = e2

    # combined evaluation (frozen OS3 scoring and decision throughout)
    configs = {
        "C1_os3_original": lambda s: run(geos[s]["os3_frozen"], scs[s]),
        "C2_front_band_original": lambda s: run(geos[s]["band"], scs[s]),
        "C3_front_layout_original": lambda s: run(geos[s]["layout"], scs[s]),
        "C4_seamref_corrected": lambda s: run(geos[s]["seam"], scs[s], *seam_ab),
        "C4_manualref_corrected": lambda s: run(geos[s]["manual"], scs[s], *seam_ab),
        "C5_front_layout_corrected": lambda s: run(geos[s]["layout"], scs[s], *seam_ab),
        "C4L_seamref_corrected_loso": lambda s: run(geos[s]["seam"], scs[s], *seam_loso[s]),
        "C5L_front_layout_corrected_loso": lambda s: run(geos[s]["layout"], scs[s], *seam_loso[s]),
        "R_seamref_original": lambda s: run(geos[s]["seam"], scs[s]),
        "R_manualref_original": lambda s: run(geos[s]["manual"], scs[s]),
        "X_front_band_corrected": lambda s: run(geos[s]["band"], scs[s], *seam_ab),
    }
    comb = {}
    for name, fn in configs.items():
        comb[name] = evaluate({s: fn(s) for s in seeds}, scs)
    out["combined"] = comb

    def gate(cfg):
        lay = [abs(e1[str(s)]["layout"]["seam"]) if e1[str(s)]["layout"] else None for s in seeds]
        c = comb[cfg]
        return {"free_edge_within_1px_of_seam": sum(x is not None and x <= GATES["free_edge_px_max"] for x in lay),
                "free_edge_abs_err_px": lay, "false_open_rate": c["all"]["false_open"]["rate"],
                "bias_7310": c["model_7310"]["raw"]["bias"], "coverage": c["all"]["coverage"],
                "pass": {"free_edge": all(x is not None and x <= GATES["free_edge_px_max"] for x in lay),
                         "false_open": c["all"]["false_open"]["rate"] <= GATES["false_open_rate_max"],
                         "bias_7310": abs(c["model_7310"]["raw"]["bias"]) < GATES["bias_7310_abs_max"]}}
    out["gates_result"] = {"C5_in_sample": gate("C5_front_layout_corrected"), "C5L_leave_one_scene_out": gate("C5L_front_layout_corrected_loso")}
    (HERE / "continuation.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    figure_e1(scs, geos, HERE / "e1_free_edge.jpg")
    figure_e2(scs, geos, seam_ab, HERE / "e2_model.jpg")
    print(json.dumps({"seam_fit": seam_ab, "gates": out["gates_result"]}, default=float))
    for name, c in comb.items():
        a = c["all"]
        print(f"{name:34s} cov {a['coverage']} acc {a['class_acc_answered']} bal {a['balanced_acc_answered']} FO {a['false_open']['count']}/{a['false_open']['of_not_open']}"
              f" mae_ans {a['mae_answered']} raw {a['raw']['mae']} | bias 7167 {c['model_7167']['raw']['bias']} 7310 {c['model_7310']['raw']['bias']} | abst {a['abstentions']}")
    return out


if __name__ == "__main__":
    main()
