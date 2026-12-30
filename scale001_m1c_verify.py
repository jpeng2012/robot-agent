#!/usr/bin/env python3
"""SCALE001-M1-C offline verifiers (feasibility experiment; protocol docs/scale001/m1c/protocol.json).

Verification contract (generic, predicate-based):
  VerificationQuery  = instruction, predicate (+ relation argument), event (kind, arm, step: commanded-gripper
                       transition, causally observable), query step, frames at or before the query step,
                       14-D commanded state / executed action / predicted-chunk history up to the query step.
  VerificationResult = status in {satisfied, violated, uncertain, not_applicable, invalid}, score (method-specific,
                       higher = more likely satisfied; NOT a calibrated probability), evidence (method inputs used),
                       observation_step.
  'not_applicable' is returned when the predicate's expected completion event has not happened yet under the declared
  runtime plan (an unsatisfied predicate during normal execution); the query builder only issues queries after the
  expected event, so all scored queries are post-event: 'violated' there is an alert.

Every method receives runtime_view(query) only: the 'gt' field (privileged, evaluation-only) is removed first.

  python scale001_m1c_verify.py features <queries.json> <out.json>      motion + image-change features (CPU)
  python scale001_m1c_verify.py clip     <queries.json> <out.json>      CLIP ViT-L/14 static + temporal features
  python scale001_m1c_verify.py smol     <queries.json> <out.json> static|temporal [limit]   SmolVLM2-500M answers
  python scale001_m1c_verify.py bench    <queries.json> <out.json>      memory / latency, GPU and CPU
"""
import glob
import json
import os
import sys
import time

import numpy as np

CLIP_DIR = os.path.expanduser("~/.cache/huggingface/hub/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41")
CLIP_TOK = "/home/user/workspace/robot_policy/external/scale001/m1c/clip_tokenizer_hf"
SMOL_DIR = os.path.expanduser("~/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/7b375e1b73b11138ff12fe22c8f2822d8fe03467")
OBJ = {"hanging_mug": "mug", "handover_block": "red block", "place_empty_cup": "cup", "stamp_seal": "seal", "stack_blocks_three": "block"}

# ---------------------------------------------------------------- declared predicate texts (frozen in the protocol)


def texts(q):
    """(question, satisfied description, violated description) from runtime fields only."""
    t, arm, R = q["task"], q["event_arm"], q["relation"]
    if q["predicate"] == "object_acquired":
        o = OBJ[t]
        return (f"Is the robot's {arm} gripper holding the {o}?", f"a robot gripper holding a {o} lifted above the table", f"an empty robot gripper, with the {o} lying on the table")
    if q["predicate"] == "object_transferred":
        return ("Is the red block now held by the robot's right gripper?", "the right robot gripper holding a red block", "a red block lying on the table, not held by the right gripper")
    if q["predicate"] == "articulation_changed":
        return ("Has the switch been flipped to its other position?", "a switch that has been flipped on", "a switch that is still off")
    c = q.get("stamp_color") or "colored"
    return {"engaged": ("Is the mug hanging on the rack?", "a mug hanging on a rack", "a mug lying on the table next to a rack"),
            "on_target": ("Is the red block on the blue pad?", "a red block lying on a blue pad", "a red block on the table away from the blue pad"),
            "on_coaster": ("Is the cup standing on the coaster?", "a cup standing on a round coaster", "a cup on the table beside a coaster"),
            "aligned": (f"Is the seal placed on the {c} pad?", f"a seal placed on a {c} square pad", f"a seal on the table away from the {c} square pad"),
            "b2_on_b1": ("Is the green block stacked on top of the red block?", "a green block stacked on top of a red block", "a green block next to a red block, not stacked"),
            "b3_on_b2": ("Is the blue block stacked on top of the green block?", "a blue block stacked on top of a green block", "a blue block next to a green block, not stacked")}[R]


CLIP_TEMPLATE = "a photo of a robot workspace: {}."


def runtime_view(q):
    return {k: v for k, v in q.items() if k not in ("gt", "episode_success")}


def cams(q):
    if q["predicate"] == "object_transferred":
        return ["head", "right"]
    if q["event_arm"] is None:
        return ["head", "left", "right"]
    return ["head", q["event_arm"]]


def frame_path(d, step, cam):
    for kind in ("pred", "grip", "last"):
        f = f"{d}/s{step:04d}_{kind}_{cam}_camera.jpg"
        if os.path.exists(f):
            return f
    raise FileNotFoundError(f"{d} s{step} {cam}")


def frame_sets(q):
    """Causal keyframes (all <= query step): initial (step 0), pre-event (latest recorded frame before the event), current."""
    d = q["frames_dir"]
    assert q["pre_event_frame"] < q["event_step"] <= q["query_step"] or q["event_kind"].startswith("oracle")
    return {"initial": {c: frame_path(d, 0, c) for c in cams(q)}, "pre": {c: frame_path(d, q["pre_event_frame"], c) for c in cams(q)},
            "current": {c: frame_path(d, q["query_step"], c) for c in cams(q)}}


# ---------------------------------------------------------------- method 0/1: motion and image-change features


def features(qpath, out):
    from PIL import Image
    Q = [runtime_view(q) for q in json.load(open(qpath))["queries"]]
    cache, res = {}, {}
    for q in Q:
        rec = os.path.dirname(q["frames_dir"])
        if rec not in cache:
            st = [json.loads(l) for l in open(f"{rec}/steps.jsonl")]
            z = np.load(f"{rec}/predicted_chunks.npz")
            cache[rec] = (np.array([s["state"] for s in st]), z["chunks"], z["prediction_step"])
        S, C, PS = cache[rec]
        t, v = q["event_step"], q["query_step"]
        w = S[max(0, v - 50):v + 1, :]
        speed = float(np.abs(np.diff(w, axis=0)).sum(1).mean()) if len(w) > 1 else 0.0
        post = S[t:v + 1, :]
        post_speed = float(np.abs(np.diff(post, axis=0)).sum(1).mean()) if len(post) > 1 else 0.0
        ci = [i for i, p in enumerate(PS) if p <= v]
        chunk_change = float(np.abs(C[ci[-1]][:50 - (PS[ci[-1]] - PS[ci[-2]])] - C[ci[-2]][PS[ci[-1]] - PS[ci[-2]]:]).mean()) if len(ci) >= 2 and PS[ci[-1]] - PS[ci[-2]] < 50 else \
            (float(np.abs(C[ci[-1]][0] - C[ci[-2]][-1]).mean()) if len(ci) >= 2 else 0.0)
        n_events = int(sum(1 for i in range(1, v + 1) for a in (6, 13) if (S[i - 1, a] >= 0.5) != (S[i, a] >= 0.5)))
        fs = frame_sets(q)
        diff = {}
        for c in fs["current"]:
            a = np.asarray(Image.open(fs["pre"][c]).convert("L"), dtype=np.float32)[::2, ::2]
            b = np.asarray(Image.open(fs["current"][c]).convert("L"), dtype=np.float32)[::2, ::2]
            a0 = np.asarray(Image.open(fs["initial"][c]).convert("L"), dtype=np.float32)[::2, ::2]
            diff[c] = (float(np.abs(a - b).mean()), float(np.abs(a0 - b).mean()))
        res[q["qid"]] = {"motion": [speed, post_speed, chunk_change, n_events, v - t],
                         "imgdiff": [np.mean([x[0] for x in diff.values()]), np.mean([x[1] for x in diff.values()]), diff["head"][0], diff["head"][1]]}
    json.dump({"feature_names": {"motion": ["commanded_speed_last50", "commanded_speed_since_event", "chunk_change_at_last_boundary", "n_gripper_events_so_far", "steps_since_event"],
                                 "imgdiff": ["mean_abs_diff_pre_vs_now_all_cams", "mean_abs_diff_initial_vs_now_all_cams", "head_pre_vs_now", "head_initial_vs_now"]},
               "features": res}, open(out, "w"))
    print("features", len(res))


# ---------------------------------------------------------------- CLIP


def clip(qpath, out):
    import torch
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None
    t0 = time.time()
    model = CLIPModel.from_pretrained(CLIP_DIR, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    tok = CLIPTokenizer.from_pretrained(CLIP_TOK)
    proc = CLIPImageProcessor.from_pretrained(CLIP_DIR)
    load_s = time.time() - t0
    Q = [runtime_view(q) for q in json.load(open(qpath))["queries"]]
    tx = {}
    for q in Q:
        _, s, v = texts(q)
        for x in (s, v):
            tx.setdefault(CLIP_TEMPLATE.format(x), None)
    keys = list(tx)
    with torch.no_grad():
        ti = tok(keys, padding=True, return_tensors="pt").to(dev)
        te = model.get_text_features(**ti)
        te = getattr(te, "pooler_output", te)
        te = torch.nn.functional.normalize(te.float(), dim=-1).cpu().numpy()
    T = dict(zip(keys, te))
    paths = sorted({p for q in Q for fs in frame_sets(q).values() for p in fs.values()})
    E = {}
    t1 = time.time()
    with torch.no_grad():
        for i in range(0, len(paths), 64):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i + 64]]
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev, dtype=model.dtype)
            ie = model.get_image_features(pixel_values=px)
            ie = getattr(ie, "pooler_output", ie)
            for p, e in zip(paths[i:i + 64], torch.nn.functional.normalize(ie.float(), dim=-1).cpu().numpy()):
                E[p] = e
    img_s = time.time() - t1
    res = {}
    for q in Q:
        _, s, v = texts(q)
        ts, tv = T[CLIP_TEMPLATE.format(s)], T[CLIP_TEMPLATE.format(v)]
        fs = frame_sets(q)
        sc = lambda p: float(100 * (E[p] @ ts - E[p] @ tv))  # noqa: E731
        now = np.mean([sc(p) for p in fs["current"].values()])
        pre = np.mean([sc(p) for p in fs["pre"].values()])
        ini = np.mean([sc(p) for p in fs["initial"].values()])
        cos_pre = np.mean([float(E[fs["current"][c]] @ E[fs["pre"][c]]) for c in fs["current"]])
        cos_ini = np.mean([float(E[fs["current"][c]] @ E[fs["initial"][c]]) for c in fs["current"]])
        res[q["qid"]] = {"static": now, "temporal": [now, pre, now - pre, ini, cos_pre, cos_ini]}
    json.dump({"temporal_feature_names": ["score_now", "score_pre_event", "score_delta", "score_initial", "cos_now_pre", "cos_now_initial"],
               "n_texts": len(keys), "n_images": len(paths), "device": dev, "load_s": round(load_s, 2), "image_embed_s": round(img_s, 2), "s_per_image": round(img_s / max(1, len(paths)), 4),
               "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if dev == "cuda" else None, "features": res}, open(out, "w"))
    print("clip", len(res), "images", len(paths), "img s", round(img_s, 1))


# ---------------------------------------------------------------- SmolVLM2


SMOL_STATIC = "Task instruction: {instr}\n{captions}\nQuestion: {question} Answer with exactly one word: yes, no, or unsure."
CAP_STATIC = {2: "Image 1: head camera now. Image 2: {w} wrist camera now.", 3: "Image 1: head camera now. Images 2-3: left and right wrist cameras now."}
CAP_TEMPORAL = {2: "Image 1: head camera at the start of the task. Images 2-3: head and {w} wrist camera just before the gripper {ev}. Images 4-5: head and {w} wrist camera now.",
                3: "Image 1: head camera at the start of the task. Images 2-4: head, left and right wrist cameras before the interaction. Images 5-7: head, left and right wrist cameras now."}


def smol_inputs(q, mode):
    fs = frame_sets(q)
    cs = cams(q)
    w = cs[1] if len(cs) == 2 else None
    ev = {"open": "opened", "close": "closed"}.get(q["event_kind"], "moved")
    if mode == "static":
        ims = [fs["current"][c] for c in cs]
        cap = CAP_STATIC[len(cs)].format(w=w)
    else:
        ims = [fs["initial"]["head"]] + [fs["pre"][c] for c in cs] + [fs["current"][c] for c in cs]
        cap = CAP_TEMPORAL[len(cs)].format(w=w, ev=ev)
    return ims, SMOL_STATIC.format(instr=q["instruction"], captions=cap, question=texts(q)[0])


def load_smol(dev):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(SMOL_DIR)
    proc.image_processor.do_image_splitting = False
    model = AutoModelForImageTextToText.from_pretrained(SMOL_DIR, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    return proc, model


def smol_answer(proc, model, q, mode, dev):
    import torch
    from PIL import Image
    ims, prompt = smol_inputs(q, mode)
    msgs = [{"role": "user", "content": [{"type": "image"} for _ in ims] + [{"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True)
    inp = proc(text=text, images=[[Image.open(p).convert("RGB") for p in ims]], return_tensors="pt").to(dev)
    inp = {k: (v.to(model.dtype) if v.is_floating_point() else v) for k, v in inp.items()}
    with torch.no_grad():
        g = model.generate(**inp, max_new_tokens=4, do_sample=False, output_scores=True, return_dict_in_generate=True)
    gen = proc.tokenizer.decode(g.sequences[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    lp = torch.log_softmax(g.scores[0][0].float(), -1)
    ids = lambda ws: sorted({proc.tokenizer.encode(w, add_special_tokens=False)[0] for w in ws})  # noqa: E731
    best = lambda ws: float(torch.logsumexp(lp[ids(ws)], 0))  # noqa: E731
    ly, ln, lu = best(["yes", "Yes", " yes", " Yes"]), best(["no", "No", " no", " No"]), best(["unsure", "Unsure", " unsure", " Unsure"])
    w = gen.lower().split()[0].strip(".,!:;\"'") if gen else ""
    status = {"yes": "satisfied", "no": "violated", "unsure": "uncertain"}.get(w, "invalid")
    return {"generated": gen, "status": status, "logp_yes": ly, "logp_no": ln, "logp_unsure": lu, "score": ly - ln, "n_images": len(ims), "prompt_tokens": int(inp["input_ids"].shape[1])}


def smol(qpath, out, mode, limit=None):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    proc, model = load_smol(dev)
    load_s = time.time() - t0
    Q = [runtime_view(q) for q in json.load(open(qpath))["queries"]]
    if limit:
        Q = Q[:int(limit)]
    res, lat = {}, []
    done = json.load(open(out))["answers"] if os.path.exists(out) else {}
    for i, q in enumerate(Q):
        if q["qid"] in done:
            res[q["qid"]] = done[q["qid"]]
            continue
        t = time.time()
        res[q["qid"]] = smol_answer(proc, model, q, mode, dev)
        if dev == "cuda":
            torch.cuda.synchronize()
        lat.append(time.time() - t)
        if i % 100 == 0:
            json.dump({"mode": mode, "answers": res}, open(out, "w"))
            print(mode, i, len(Q), round(np.mean(lat), 3), flush=True)
    json.dump({"mode": mode, "device": dev, "load_s": round(load_s, 2), "median_latency_s": round(float(np.median(lat)), 4) if lat else None,
               "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if dev == "cuda" else None, "answers": res}, open(out, "w"))
    print("smol", mode, len(res), "median s", round(float(np.median(lat)), 3) if lat else None)


# ---------------------------------------------------------------- resource benchmark


def bench(qpath, out):
    """Per-verifier memory and latency, each model alone, on GPU (peak allocated) and CPU (wall), on a fixed sample of
    the first 20 fit-partition queries."""
    import torch
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer
    Q = [runtime_view(q) for q in json.load(open(qpath))["queries"] if q["partition"] == "fit"][:20]
    R = {}
    for dev in ("cuda", "cpu"):
        if dev == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        m = CLIPModel.from_pretrained(CLIP_DIR, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
        tok, proc = CLIPTokenizer.from_pretrained(CLIP_TOK), CLIPImageProcessor.from_pretrained(CLIP_DIR)
        lat = []
        with torch.no_grad():
            for q in Q:
                t = time.time()
                fs = frame_sets(q)
                ims = [Image.open(p).convert("RGB") for p in list(fs["current"].values())]
                px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev, dtype=m.dtype)
                m.get_image_features(pixel_values=px)
                _, s, v = texts(q)
                m.get_text_features(**tok([CLIP_TEMPLATE.format(s), CLIP_TEMPLATE.format(v)], padding=True, return_tensors="pt").to(dev))
                if dev == "cuda":
                    torch.cuda.synchronize()
                lat.append(time.time() - t)
        R[f"clip_{dev}"] = {"median_s_per_query": round(float(np.median(lat[2:])), 4), "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if dev == "cuda" else None,
                            "params_m": round(sum(p.numel() for p in m.parameters()) / 1e6, 1)}
        del m
        for mode in ("static", "temporal"):
            if dev == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            proc_s, model = load_smol(dev)
            lat = []
            for q in Q[:8 if dev == "cpu" else 20]:
                t = time.time()
                smol_answer(proc_s, model, q, mode, dev)
                if dev == "cuda":
                    torch.cuda.synchronize()
                lat.append(time.time() - t)
            R[f"smol_{mode}_{dev}"] = {"median_s_per_query": round(float(np.median(lat[1:])), 4), "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if dev == "cuda" else None,
                                       "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}
            del model
        print(dev, {k: v for k, v in R.items() if k.endswith(dev)}, flush=True)
    R["note"] = "each model alone, batch 1, frames from disk; GPU numbers = torch peak allocated (the CUDA context adds roughly 0.3-0.5 GB); CPU = all host cores, no simulator running"
    json.dump(R, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "features" and len(a) == 3:
        features(a[1], a[2])
    elif a and a[0] == "clip" and len(a) == 3:
        clip(a[1], a[2])
    elif a and a[0] == "smol" and len(a) in (4, 5):
        smol(*a[1:])
    elif a and a[0] == "bench" and len(a) == 3:
        bench(a[1], a[2])
    else:
        sys.exit(__doc__)
