#!/usr/bin/env python3
"""SCALE001-M3-P2-S0 semantic scoring of geometric-proposal crops with EXISTING local pretrained models (policy-venv;
offline, no download: HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE are forced). CONVENTIONAL DIAGNOSTIC REFERENCES, not
generated capabilities. Frozen by docs/scale001/s0/protocol_s0.json before any model output existed.

  python scale001_s0_semantic.py score <model> [--device cpu|cuda]   -> external/scale001/out/s0/scores_<model>.jsonl
  python scale001_s0_semantic.py bench <model> [--device ...]         load / per-crop / batched latency and memory

Models: r18 (torchvision ResNet-18 IMAGENET1K_V1), r50 (timm ResNet-50 a1 weights in the torchvision layout), vitb16
(torchvision ViT-B/16 IMAGENET1K_V1), clip (openai/clip-vit-large-patch14, fixed prompt set), vlm (SmolVLM2-500M-Instruct,
fixed yes / no question). Inputs: ONLY an RGB crop of the head-camera image around a v4 proposal box (crop()); no mask,
depth, label, pose or id reaches a model."""
import json
import os
import resource
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_p2_scorer as S  # noqa: E402

OUT = S.OUT / "s0"
TORCH_HUB = Path.home() / ".cache/torch/hub/checkpoints"
HF = Path.home() / ".cache/huggingface/hub"
CLIP_TOK = ROOT.parent / "external/scale001/m1c/clip_tokenizer_hf"   # M1c rebuild of the canonical OpenAI CLIP BPE (no download); the cached snapshot has no tokenizer files
PADS = (1.0, 1.5, 2.0)
PRIMARY_PAD = 1.5
IMAGENET_MEAN, IMAGENET_STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
FILL = tuple(int(round(255 * m)) for m in IMAGENET_MEAN)
MUG, CUP = 504, 968
DRINKWARE = (504, 968, 438, 441, 647, 725, 849, 899, 901)          # coffee mug, cup, beaker, beer glass, measuring cup, pitcher, teapot, water jug, whiskey jug
CLIP_PROMPTS = {"mug": ["a photo of a mug.", "a photo of a coffee mug."],
                "other": ["a photo of a cup.", "a photo of a bowl.", "a photo of a robot arm.", "a photo of a robot gripper.", "a photo of a switch.",
                          "a photo of a block.", "a photo of a metal rack.", "a photo of a table."]}
VLM_QUESTION = "Is there a mug in this image? Answer yes or no."
PARTS, CONDS = ("acquisition", "dev", "confirmation"), ("rgbd", "depth_noise")


def crop(rgb, bbox, pad):
    """Square crop centred on the proposal box, side = pad * max(w, h, 16) px; outside the image filled with the
    ImageNet mean colour. Returns uint8 HxWx3 (side x side)."""
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = int(round(pad * max(x1 - x0 + 1, y1 - y0 + 1, 16)))
    a, b = int(round(cx - side / 2.0)), int(round(cy - side / 2.0))
    H, W = rgb.shape[:2]
    out = np.empty((side, side, 3), np.uint8)
    out[:] = FILL
    sx0, sy0, sx1, sy1 = max(0, a), max(0, b), min(W, a + side), min(H, b + side)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - b:sy1 - b, sx0 - a:sx1 - a] = rgb[sy0:sy1, sx0:sx1]
    return out


def _imagenet_tensor(crops, size=224):
    x = np.stack([cv2.resize(c, (size, size), interpolation=cv2.INTER_CUBIC) for c in crops]).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(0, 3, 1, 2).astype(np.float32))


class ImageNetModel:
    def __init__(self, name, device):
        import torchvision
        f = {"r18": ("resnet18", "resnet18-f37072fd.pth"), "r50": ("resnet50", "resnet50_a1_0-14fe96d1.pth"), "vitb16": ("vit_b_16", "vit_b_16-c867db91.pth")}[name]
        self.m = getattr(torchvision.models, f[0])()
        sd = torch.load(TORCH_HUB / f[1], map_location="cpu")
        self.m.load_state_dict(sd)
        self.m.eval().to(device)
        self.device = device

    @torch.no_grad()
    def __call__(self, crops):
        p = torch.softmax(self.m(_imagenet_tensor(crops).to(self.device)).float(), 1).cpu().numpy()
        out = []
        for q in p:
            top = np.argsort(-q)[:5]
            out.append({"score": float(q[MUG]), "cup": float(q[CUP]), "drinkware": float(q[list(DRINKWARE)].sum()), "top5": [[int(i), round(float(q[i]), 4)] for i in top]})
        return out


def _feat(o):
    """transformers 5 returns a model output from get_*_features; its pooler_output is the projected embedding."""
    return o if isinstance(o, torch.Tensor) else o.pooler_output


class ClipModel:
    def __init__(self, device):
        from transformers import CLIPModel, CLIPProcessor, CLIPTokenizerFast
        p = next((HF / "models--openai--clip-vit-large-patch14/snapshots").iterdir())
        self.proc, self.m = CLIPProcessor.from_pretrained(p, tokenizer=CLIPTokenizerFast.from_pretrained(CLIP_TOK)), CLIPModel.from_pretrained(p).eval().to(device)
        self.device = device
        self.prompts = CLIP_PROMPTS["mug"] + CLIP_PROMPTS["other"]
        with torch.no_grad():
            t = self.proc(text=self.prompts, return_tensors="pt", padding=True).to(device)
            e = _feat(self.m.get_text_features(**t))
            self.text = e / e.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def __call__(self, crops):
        x = self.proc(images=list(crops), return_tensors="pt").to(self.device)
        e = _feat(self.m.get_image_features(**x))
        e = e / e.norm(dim=-1, keepdim=True)
        p = torch.softmax(self.m.logit_scale.exp() * e @ self.text.T, 1).float().cpu().numpy()
        nm = len(CLIP_PROMPTS["mug"])
        return [{"score": float(q[:nm].sum()), "per_prompt": [round(float(v), 4) for v in q]} for q in p]


class VlmModel:
    def __init__(self, device):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        import transformers.models.smolvlm.processing_smolvlm as PSV
        if PSV.num2words is None:                     # only the video-intro path uses num2words; still images never call it

            def _no_video(*a, **k):
                raise RuntimeError("video prompts are not supported in S0 (num2words is not installed)")
            PSV.num2words = _no_video
        p = next((HF / "models--HuggingFaceTB--SmolVLM2-500M-Instruct/snapshots").iterdir())
        self.proc = AutoProcessor.from_pretrained(p)
        self.m = AutoModelForImageTextToText.from_pretrained(p, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32).eval().to(device)
        self.device = device
        tok = self.proc.tokenizer
        self.yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes", "yes", " yes")]
        self.no = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No", "no", " no")]
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VLM_QUESTION}]}]
        self.prompt = self.proc.apply_chat_template(msg, add_generation_prompt=True)

    @torch.no_grad()
    def __call__(self, crops):
        from PIL import Image
        out = []
        for c in crops:
            x = self.proc(text=[self.prompt], images=[[Image.fromarray(c)]], return_tensors="pt").to(self.device)
            logits = self.m(**x).logits[0, -1].float()
            ly, ln = torch.logsumexp(logits[self.yes], 0), torch.logsumexp(logits[self.no], 0)
            out.append({"score": float(torch.sigmoid(ly - ln))})
        return out


def load(name, device):
    return ClipModel(device) if name == "clip" else VlmModel(device) if name == "vlm" else ImageNetModel(name, device)


def crop_jobs(model):
    """(key, rgb-file, bbox, pad) for every scored crop: primary set (v4 proposals with s > 0) at all PADS (VLM: primary
    pad only); secondary set (every evaluated component) at the primary pad (VLM: not scored)."""
    jobs = []
    for part in PARTS:
        files = {f"{src}/{coll}/{e.name}/{f.stem}": f for src, coll, inp, _ in S.roots(part) for e in sorted(x for x in inp.iterdir() if x.is_dir()) for f in sorted(e.glob("s*.npz"))}
        for cond in CONDS:
            for ln in open(OUT / f"proposals_{part}_{cond}.jsonl"):
                r = json.loads(ln)
                for p in r.get("proposals", []):
                    if p.get("bbox") is None:
                        continue
                    primary = p["s"] is not None and p["s"] > 0
                    pads = (PRIMARY_PAD,) if model == "vlm" else (PADS if primary else (PRIMARY_PAD,))
                    if model == "vlm" and not primary:
                        continue
                    for pad in pads:
                        jobs.append(((part, cond, r["item"], p["k"], pad), files[r["item"]], tuple(p["bbox"]), pad))
    return jobs


def score(model, device):
    t0 = time.time()
    m = load(model, device)
    jobs = crop_jobs(model)
    bs = 1 if model == "vlm" else 64
    rgb_cache = {}
    with open(OUT / f"scores_{model}.jsonl", "w") as fo:
        for i in range(0, len(jobs), bs):
            chunk = jobs[i:i + bs]
            crops = []
            for _, f, bbox, pad in chunk:
                if f not in rgb_cache:
                    if len(rgb_cache) > 256:
                        rgb_cache.clear()
                    rgb_cache[f] = np.load(f)["rgb_head_camera"]
                crops.append(crop(rgb_cache[f], bbox, pad))
            for (key, _, _, _), res in zip(chunk, m(crops)):
                fo.write(json.dumps({"part": key[0], "cond": key[1], "item": key[2], "k": key[3], "pad": key[4], **res}) + "\n")
    rec = {"model": model, "device": device, "crops": len(jobs), "wall_s": round(time.time() - t0, 1), "host_peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
           "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device == "cuda" else None}
    with open(OUT / "score_runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    if device == "cuda":
        with open(OUT / "gpu_ledger.jsonl", "a") as f:
            f.write(json.dumps({"what": f"score {model}", "wall_s": rec["wall_s"], "t": time.time()}) + "\n")
    print(json.dumps(rec))


def bench(model, device, n=64):
    """Cold start (import + weights) and steady state (weights resident): 1 crop, 4 crops, batched; peak RSS."""
    t0 = time.time()
    m = load(model, device)
    cold = time.time() - t0
    rng = np.random.default_rng(0)
    crops = [rng.integers(0, 255, (72, 72, 3), dtype=np.uint8) for _ in range(n)]
    m(crops[:1])
    res = {}
    for k in (1, 4) + (() if model == "vlm" else (16,)):
        ts = []
        for j in range(12):
            if device == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            m(crops[:k])
            if device == "cuda":
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        res[f"batch_{k}_s"] = {"median": round(float(np.median(ts)), 4), "p95": round(float(np.percentile(ts, 95)), 4)}
    rec = {"model": model, "device": device, "threads": torch.get_num_threads(), "cold_start_s": round(cold, 2), **res,
           "host_peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
           "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device == "cuda" else None}
    with open(OUT / "bench.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    if device == "cuda":
        with open(OUT / "gpu_ledger.jsonl", "a") as f:
            f.write(json.dumps({"what": f"bench {model}", "wall_s": round(time.time() - t0, 1), "t": time.time()}) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    a = sys.argv[1:]
    dev = a[a.index("--device") + 1] if "--device" in a else "cpu"
    if dev == "cpu":
        torch.set_num_threads(4)
    if len(a) >= 2 and a[0] == "score":
        score(a[1], dev)
    elif len(a) >= 2 and a[0] == "bench":
        bench(a[1], dev)
    else:
        sys.exit(__doc__)
