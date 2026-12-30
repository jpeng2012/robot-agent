#!/usr/bin/env python3
"""SCALE001-M2 A2: bounded relation-verification reassessment on the timing-matched post-release diagnostic data
(protocol docs/scale001/m2/a2_protocol.json). Reuses the M1-C methods, prompts and model code unchanged
(scale001_m1c_verify.py) and the M1-C fitting procedure on the M1-C fit partition (scale001_m1c_eval.run_scores);
nothing is fitted on the new data. Methods that need policy commands after the release (M0 motion) are not
applicable to the hold convention.

  python scale001_m2_reassess.py labels <a1_dir> <out.json>          ground truth + validity (CPU)
  python scale001_m2_reassess.py models <labels.json> <out.json>     CLIP + SmolVLM + image change on the diagnostic frames
  python scale001_m2_reassess.py evaluate <labels.json> <models.json> <m1c_dir> <out.json>"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_m1b2_labels as LB  # noqa: E402

OBS_PRIMARY = 25


def labels(a1, out):
    done = [json.loads(l) for l in open(f"{a1}/events_done.jsonl")]
    evs = [d for d in done if "event_id" in d]
    rows = []
    for ev in evs:
        P = [json.loads(l) for l in open(f"{a1}/{ev['priv_file']}")]
        H, recs = P[0], {r["step"]: r for r in P[1:] if "step" in r}
        Lv = [json.loads(l) for l in open(ev["live_priv"])]
        Hl, live = Lv[0], {r["step"]: r for r in Lv[1:] if "step" in r}
        b, R = ev["branch_step"], ev["relation"]
        rel_rep = LB.relations(ev["task"], recs[b], H).get(R)
        rel_live = LB.relations(ev["task"], live[b], Hl).get(R) if b in live else None
        dev = max(abs(x - y) for k in recs[b]["objects"] for x, y in zip(recs[b]["objects"][k][:3], live[b]["objects"][k][:3])) if b in live else None
        st = {o: bool(LB.relations(ev["task"], recs[b + o], H).get(R)) for o in (10, 25, 50)}
        steps = [json.loads(l) for l in open(ev["steps_path"].replace("/out", "/home/user/workspace/robot_policy/external/scale001/out"))]
        t = ev["release_step"]
        arm = "left" if (steps[t - 1]["state"][6] < 0.5 <= steps[t]["state"][6]) else "right"
        rows.append({**{k: ev[k] for k in ("event_id", "task", "seed", "rollout", "relation", "release_index", "release_step", "official_success", "official_steps", "branch_step", "pre_frame", "frames_dir", "partition_m1c")},
                     "event_arm": arm, "valid": rel_rep == rel_live, "replay_vs_live_max_object_dev_m": dev, "relation_at_branch_replay": rel_rep, "relation_at_branch_live": rel_live,
                     "relation_after_hold": {str(k): v for k, v in st.items()}, "gt_primary": "satisfied" if st[OBS_PRIMARY] else "violated",
                     "official_success_but_relation_fails_after_settling": bool(ev["official_success"] and not st[OBS_PRIMARY])})
    json.dump({"note": "privileged, evaluation-only ground truth at b+10/25/50 of the hold segment", "rows": rows,
               "stopped": [d for d in done if "stopped_before" in d]}, open(out, "w"), indent=1)
    print(len(rows), "events;", sum(r["valid"] for r in rows), "valid")


def _q(r, offset=OBS_PRIMARY):
    """M1-C-shaped runtime view of a diagnostic query (no ground truth)."""
    return {"qid": f"{r['event_id']}|b+{offset}", "task": r["task"], "event_arm": r["event_arm"], "predicate": "relation", "relation": r["relation"],
            "event_kind": "open", "instruction": r.get("instruction"), "stamp_color": r.get("stamp_color")}


def models(lp, out):
    import torch
    from PIL import Image
    import scale001_m1c_verify as V
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer
    D = json.load(open(lp))
    rows = [r for r in D["rows"] if r["valid"]]
    from scale001_m1c_data import stamp_color
    host = "/home/user/workspace/robot_policy/external/scale001/out"
    eps = {(e["task"], e["seed"], e["rollout"]): e for e in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs/scale001/m1c/queries.json")))["episodes"]}
    for r in rows:
        r["instruction"] = eps[(r["task"], r["seed"], r["rollout"])]["instruction"]
        r["stamp_color"] = stamp_color(r["instruction"]) if r["task"] == "stamp_seal" else None
    fd = lambda r: r["frames_dir"].replace("/out", host)  # noqa: E731
    cams = lambda r: ["head", r["event_arm"]]  # noqa: E731
    fr = lambda r, step, kind, c: f"{fd(r)}/s{step:04d}_{kind}_{c}_camera.jpg"  # noqa: E731
    dev = "cuda"
    res = {"rows": {}}
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    clip = CLIPModel.from_pretrained(V.CLIP_DIR, torch_dtype=torch.float16).to(dev).eval()
    tok, proc = CLIPTokenizer.from_pretrained(V.CLIP_TOK), CLIPImageProcessor.from_pretrained(V.CLIP_DIR)

    def emb(path):
        with torch.no_grad():
            px = proc(images=[Image.open(path).convert("RGB")], return_tensors="pt")["pixel_values"].to(dev, dtype=clip.dtype)
            e = clip.get_image_features(pixel_values=px)
            e = getattr(e, "pooler_output", e)
            return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()[0]

    def temb(s):
        with torch.no_grad():
            e = clip.get_text_features(**tok([V.CLIP_TEMPLATE.format(s)], padding=True, return_tensors="pt").to(dev))
            e = getattr(e, "pooler_output", e)
            return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()[0]
    for r in rows:
        q = _q(r)
        _, s, v = V.texts(q)
        ts, tv = temb(s), temb(v)
        b = r["branch_step"]
        out_r = {"instruction": r["instruction"], "stamp_color": r["stamp_color"]}
        for off in (10, 25, 50):
            now = {c: emb(fr(r, b + off, "diag", c)) for c in cams(r)}
            pre = {c: emb(fr(r, r["pre_frame"], "pre", c)) for c in cams(r)}
            ini = {c: emb(fr(r, 0, "initial", c)) for c in cams(r)}
            sc = lambda e: float(100 * (e @ ts - e @ tv))  # noqa: E731
            sn, sp, si = np.mean([sc(e) for e in now.values()]), np.mean([sc(e) for e in pre.values()]), np.mean([sc(e) for e in ini.values()])
            out_r[f"clip_b+{off}"] = {"static": sn, "temporal": [sn, sp, sn - sp, si, np.mean([float(now[c] @ pre[c]) for c in now]), np.mean([float(now[c] @ ini[c]) for c in now])]}
            g = lambda p: np.asarray(Image.open(p).convert("L"), dtype=np.float32)[::2, ::2]  # noqa: E731
            dpre = {c: float(np.abs(g(fr(r, r["pre_frame"], "pre", c)) - g(fr(r, b + off, "diag", c))).mean()) for c in cams(r)}
            dini = {c: float(np.abs(g(fr(r, 0, "initial", c)) - g(fr(r, b + off, "diag", c))).mean()) for c in cams(r)}
            out_r[f"imgdiff_b+{off}"] = [np.mean(list(dpre.values())), np.mean(list(dini.values())), dpre["head"], dini["head"]]
        res["rows"][r["event_id"]] = out_r
    res["clip_s"] = round(time.time() - t0, 1)
    del clip
    torch.cuda.empty_cache()
    proc_s, model = V.load_smol(dev)
    t1 = time.time()
    for r in rows:
        b = r["branch_step"]
        for off in (25,):
            q = {**_q(r, off), "instruction": res["rows"][r["event_id"]]["instruction"], "stamp_color": res["rows"][r["event_id"]]["stamp_color"]}
            fs = {"initial": {c: fr(r, 0, "initial", c) for c in cams(r)}, "pre": {c: fr(r, r["pre_frame"], "pre", c) for c in cams(r)}, "current": {c: fr(r, b + off, "diag", c) for c in cams(r)}}
            V.frame_sets = (lambda fs_: (lambda qq: fs_))(fs)        # same keyframe roles as M1-C, diagnostic file names
            for mode in ("static", "temporal"):
                res["rows"][r["event_id"]][f"smol_{mode}_b+{off}"] = V.smol_answer(proc_s, model, q, mode, dev)
    res["smol_s"] = round(time.time() - t1, 1)
    res["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    json.dump(res, open(out, "w"), default=float)
    print("models", len(rows), res["clip_s"], res["smol_s"])


def auc(score, y):
    """P(score of a satisfied > score of a violated); y = 1 satisfied."""
    s, y = np.asarray(score, float), np.asarray(y, int)
    p, n = s[y == 1], s[y == 0]
    if not len(p) or not len(n):
        return None
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in p for b in n]))


def evaluate(lp, mp, m1c, out):
    import scale001_m1c_eval as E
    D = json.load(open(lp))
    Mo = json.load(open(mp))["rows"]
    rows = [r for r in D["rows"] if r["valid"] and r["event_id"] in Mo]
    Q1 = json.load(open(f"{m1c}/queries.json"))["queries"]
    F1, C1 = json.load(open(f"{m1c}/features.json"))["features"], json.load(open(f"{m1c}/clip.json"))["features"]
    S1, T1 = json.load(open(f"{m1c}/smol_static.json"))["answers"], json.load(open(f"{m1c}/smol_temporal.json"))["answers"]
    fitQ = [q for q in Q1 if q["partition"] == "fit" and q["gt"].get("available") and q["gt"].get("state") in ("satisfied", "violated")]
    rng = np.random.default_rng(20261202)
    R = {"class_balance": {}, "event_time": {}, "per_offset": {}}
    for task in sorted({r["task"] for r in rows}):
        rr = [r for r in rows if r["task"] == task]
        R["class_balance"][task] = {"events": len(rr), "satisfied_b+25": sum(r["gt_primary"] == "satisfied" for r in rr), "violated_b+25": sum(r["gt_primary"] == "violated" for r in rr),
                                    "official_success_but_fails_after_settling": sum(r["official_success_but_relation_fails_after_settling"] for r in rr),
                                    "official_failure_but_holds_after_settling": sum((not r["official_success"]) and r["gt_primary"] == "satisfied" for r in rr)}
        for cls in ("satisfied", "violated"):
            ts = [r["release_step"] for r in rr if r["gt_primary"] == cls]
            R["event_time"][f"{task}|{cls}"] = {"n": len(ts), "release_step_median": float(np.median(ts)) if ts else None, "min": min(ts) if ts else None, "max": max(ts) if ts else None,
                                                "elapsed_since_release_at_query": 2 + 25}
    for off in (10, 25, 50):
        y = np.array([r["relation_after_hold"][str(off)] for r in rows], int)
        new = []
        for r in rows:
            mo = Mo[r["event_id"]]
            q = {**_q(r, off), "instruction": mo["instruction"], "stamp_color": mo["stamp_color"], "partition": "new", "pair": f"{r['task']}|{r['seed']}",
                 "gt": {"available": True, "state": "satisfied" if r["relation_after_hold"][str(off)] else "violated"}}
            new.append(q)
            F1[q["qid"]] = {"motion": [0.0] * 5, "imgdiff": mo[f"imgdiff_b+{off}"]}
            C1[q["qid"]] = mo[f"clip_b+{off}"]
            if off == 25:
                S1[q["qid"]], T1[q["qid"]] = mo["smol_static_b+25"], mo["smol_temporal_b+25"]
        X = E.method_inputs(None, F1, C1, S1, T1)
        res = {"n": len(rows), "satisfied": int(y.sum()), "violated": int(len(y) - y.sum()), "methods": {}}
        scores = {"timing_only_release_step": [r["release_step"] for r in rows], "image_change_head_pre_vs_now": [-F1[q["qid"]]["imgdiff"][2] for q in new],
                  "clip_static_score": [C1[q["qid"]]["static"] for q in new]}
        if off == 25:
            scores.update({"smol_static_logp_yes_minus_no": [S1[q["qid"]]["score"] for q in new], "smol_temporal_logp_yes_minus_no": [T1[q["qid"]]["score"] for q in new]})
        pairs = sorted({q["pair"] for q in new})
        for name, sc in scores.items():
            a = auc(sc, y)
            bs = []
            for _ in range(1000):
                pick = rng.choice(len(pairs), len(pairs))
                idx = [i for p in pick for i, q in enumerate(new) if q["pair"] == pairs[p]]
                v = auc([sc[i] for i in idx], y[idx])
                if v is not None:
                    bs.append(v)
            res["methods"][f"AUC:{name}"] = {"auc": None if a is None else round(a, 3), "ci95_pair_bootstrap": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)] if bs else None}
        meths = ["M1_image_change", "M2_clip_static", "M3_clip_temporal"] + (["M4b_smol_static_score", "M5b_smol_temporal_score"] if off == 25 else [])
        for m in meths:
            st, info = E.run_scores(new, fitQ, X, m)
            res["methods"][m] = {"frozen_m1c_rule": info.get("relation"), **_m(new, st)}
        if off == 25:
            for m, A in (("M4a_smol_static_answer", S1), ("M5a_smol_temporal_answer", T1)):
                st = {q["qid"]: A[q["qid"]]["status"] if A[q["qid"]]["status"] != "invalid" else "uncertain" for q in new}
                res["methods"][m] = {**_m(new, st), "answers": {k: sum(A[q["qid"]]["status"] == k for q in new) for k in ("satisfied", "violated", "uncertain", "invalid")}}
        R["per_offset"][f"b+{off}"] = res
    R["per_task_b+25"] = {}
    for task in sorted({r["task"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["task"] == task]
        y = np.array([rows[i]["relation_after_hold"]["25"] for i in idx], int)
        R["per_task_b+25"][task] = {"n": len(idx), "satisfied": int(y.sum()), "clip_static_auc": auc([Mo[rows[i]["event_id"]]["clip_b+25"]["static"] for i in idx], y),
                                    "smol_static_auc": auc([Mo[rows[i]["event_id"]]["smol_static_b+25"]["score"] for i in idx], y),
                                    "smol_temporal_auc": auc([Mo[rows[i]["event_id"]]["smol_temporal_b+25"]["score"] for i in idx], y),
                                    "image_change_auc": auc([-Mo[rows[i]["event_id"]]["imgdiff_b+25"][2] for i in idx], y)}
    json.dump(R, open(out, "w"), indent=1, default=float)
    print(json.dumps(R["class_balance"], indent=0))
    for k, v in R["per_offset"].items():
        print(k, v["n"], v["satisfied"], {m: (x.get("auc") if "auc" in x else (x.get("precision"), x.get("recall"), x.get("coverage"), x.get("balanced_accuracy"))) for m, x in v["methods"].items()})
    print(json.dumps(R["per_task_b+25"], indent=0))


def _m(Q, st):
    al = [q for q in Q if st[q["qid"]] == "violated"]
    cov = [q for q in Q if st[q["qid"]] in ("satisfied", "violated")]
    pos = [q for q in cov if q["gt"]["state"] == "violated"]
    neg = [q for q in cov if q["gt"]["state"] == "satisfied"]
    return {"precision": round(sum(q["gt"]["state"] == "violated" for q in al) / len(al), 3) if al else None,
            "recall": round(sum(q["gt"]["state"] == "violated" for q in al) / max(1, sum(q["gt"]["state"] == "violated" for q in Q)), 3),
            "coverage": round(len(cov) / len(Q), 3), "abstention": round(1 - len(cov) / len(Q), 3),
            "balanced_accuracy": round(0.5 * (np.mean([st[q["qid"]] == "violated" for q in pos]) + np.mean([st[q["qid"]] == "satisfied" for q in neg])), 3) if pos and neg else None,
            "false_alerts_on_satisfied": sum(q["gt"]["state"] == "satisfied" for q in al)}


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "labels" and len(a) == 3:
        labels(a[1], a[2])
    elif a and a[0] == "models" and len(a) == 3:
        models(a[1], a[2])
    elif a and a[0] == "evaluate" and len(a) == 5:
        evaluate(*a[1:])
    else:
        sys.exit(__doc__)
