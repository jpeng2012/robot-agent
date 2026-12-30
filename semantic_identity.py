#!/usr/bin/env python3
"""Generic restricted semantic-identity inference adapter (SCALE001-M3-P2-S0 proposal; host side, policy-venv).

    score_object_identity(regions, description) -> [{"status", "score", "competitors", ...}, ...]

A pretrained host-resident classifier (default: torchvision ResNet-18 IMAGENET1K_V1, weights verified by sha256)
scores RGB crops of the CURRENT observation, located by caller-supplied regions. The sandboxed provider never receives
the model, its weights, files, the network or arbitrary host execution: it can only ask for scores of at most
MAX_REGIONS regions of the image it was given, at most MAX_CALLS times per observation, for a description from a
declared vocabulary. Scores are raw classifier probabilities: NOT calibrated, and documented as such.

Integration (no change to the M3 child or runtime): IdentityService.handler is the `handler(op, args)` of
robot_agent.code_sandbox.Sandbox (whose RPC channel already enforces a host-side RPC budget, a line limit and fails
closed); scale001_s0_cap_child.py exposes the single RPC as a function; the host sets the current observation with
IdentityService.begin(rgb) before each item and reads the accounting with end()."""
import hashlib
import time
from pathlib import Path

import numpy as np

WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
WEIGHTS_SHA256_PREFIX = "f37072fd"          # torchvision's published hash prefix (file name)
VOCAB = {                                     # description -> ImageNet-1k classes (declared; anything else is unsupported)
    "mug": (504,),                            # coffee mug
    "cup": (968,),
    "bowl": (659, 809),                       # mixing bowl, soup bowl
    "bottle": (440, 720, 898, 907),           # beer, pill, water, wine bottle
}
MAX_REGIONS, MAX_CALLS, MIN_SIDE, PAD, INPUT = 4, 2, 8, 1.5, 224
IMAGENET_MEAN, IMAGENET_STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
FILL = tuple(int(round(255 * m)) for m in IMAGENET_MEAN)


def crop(rgb, box, pad=PAD):
    """The frozen S0 crop: square, centred on the box, side = pad * max(w, h, 16), outside filled with the mean colour."""
    x0, y0, x1, y1 = box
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


def validate(args, shape):
    """-> (regions, description). Raises ValueError / TypeError (returned to the caller as an RPC error)."""
    if not isinstance(args, dict) or set(args) - {"regions", "description"}:
        raise TypeError("arguments: {'regions': [[x0, y0, x1, y1], ...], 'description': str}")
    desc, regs = args.get("description"), args.get("regions")
    if not isinstance(desc, str) or len(desc) > 40:
        raise TypeError("description must be a short string")
    if not isinstance(regs, list) or not 1 <= len(regs) <= MAX_REGIONS:
        raise ValueError(f"1 to {MAX_REGIONS} regions per call")
    H, W = shape[:2]
    out = []
    for r in regs:
        if not (isinstance(r, list) and len(r) == 4 and all(isinstance(v, int) and not isinstance(v, bool) for v in r)):
            raise TypeError("a region is [x0, y0, x1, y1] of integers")
        x0, y0, x1, y1 = r
        if not (0 <= x0 <= x1 < W and 0 <= y0 <= y1 < H):
            raise ValueError(f"region {r} outside the {W}x{H} image")
        if x1 - x0 + 1 < MIN_SIDE or y1 - y0 + 1 < MIN_SIDE:
            raise ValueError(f"region {r} smaller than {MIN_SIDE} px")
        out.append(r)
    return out, desc.strip().lower()


class IdentityScorer:
    """The pretrained model, resident in the host process."""

    def __init__(self, threads=4):
        import torch
        import torchvision
        if not WEIGHTS.exists():
            raise FileNotFoundError("ResNet-18 weights are not in the local cache (no download is attempted)")
        h = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
        if not h.startswith(WEIGHTS_SHA256_PREFIX):
            raise ValueError("ResNet-18 weight hash mismatch")
        torch.set_num_threads(threads)
        self.torch, self.sha256 = torch, h
        self.m = torchvision.models.resnet18()
        self.m.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
        self.m.eval()

    def __call__(self, crops):
        import cv2
        x = np.stack([cv2.resize(c, (INPUT, INPUT), interpolation=cv2.INTER_CUBIC) for c in crops]).astype(np.float32) / 255.0
        x = ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(0, 3, 1, 2).astype(np.float32)
        with self.torch.no_grad():
            return self.torch.softmax(self.m(self.torch.from_numpy(x)), 1).numpy()


class IdentityService:
    """Per-observation context + the sandbox RPC handler. Accounting: calls, regions, seconds per observation."""
    OP = "score_object_identity"

    def __init__(self, scorer):
        self.scorer, self.rgb, self.acct = scorer, None, None

    def begin(self, rgb):
        self.rgb = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
        self.acct = {"calls": 0, "regions": 0, "seconds": 0.0, "rejected": 0}

    def end(self):
        a, self.rgb, self.acct = self.acct, None, None
        return a

    def handler(self, op, args):
        if op != self.OP:
            raise ValueError(f"unsupported operation {op!r}; supported: {self.OP}")
        if self.rgb is None:
            raise ValueError("no current observation")
        if self.acct["calls"] >= MAX_CALLS:
            self.acct["rejected"] += 1
            raise ValueError(f"at most {MAX_CALLS} identity calls per observation")
        try:
            regions, desc = validate(args, self.rgb.shape)
        except (TypeError, ValueError):
            self.acct["rejected"] += 1
            raise
        self.acct["calls"] += 1
        if desc not in VOCAB:
            return [{"status": "unsupported_object", "supported": sorted(VOCAB)} for _ in regions]
        t = time.perf_counter()
        P = self.scorer([crop(self.rgb, r) for r in regions])
        self.acct["seconds"] += time.perf_counter() - t
        self.acct["regions"] += len(regions)
        cls = VOCAB[desc]
        out = []
        for p in P:
            comp = {k: round(float(p[list(v)].sum()), 4) for k, v in VOCAB.items() if k != desc}
            out.append({"status": "ok", "score": round(float(p[list(cls)].sum()), 5), "competitors": comp, "calibrated": False})
        return out
