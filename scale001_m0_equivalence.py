#!/usr/bin/env python3
"""SCALE001-M0-R: numerical equivalence of the original and the amended checkpoint configuration.

  <policy-venv python> scale001_m0_equivalence.py run <checkpoint_dir> <out.pt>     one configuration, one process
  <policy-venv python> scale001_m0_equivalence.py compare <ref.pt> <other.pt> [...]   bitwise and numeric comparison

`run` loads the policy and its processors exactly as the card shows, builds ONE fixed batch (three synthetic
240x320 RGB images, a 14-D state, the instruction 'turn switch'), runs the preprocessor, then predict_action_chunk
with an explicitly supplied starting noise (seeded on the CPU, shape (1, chunk_size, max_action_dim)), then the
postprocessor on the whole chunk. Inputs and noise are byte-identical across runs. Everything is saved on the CPU."""
import sys

import torch


def batch():
    g = torch.Generator().manual_seed(20261201)
    b = {f"observation.images.{k}": torch.rand(1, 3, 240, 320, generator=g) for k in ("cam_high", "cam_left_wrist", "cam_right_wrist")}
    b["observation.state"] = (torch.rand(1, 14, generator=g) - 0.5) * 2.0
    b["task"] = ["turn switch"]
    return b


def run(ckpt, out):
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.pi05 import PI05Policy
    import os
    if os.environ.get("M0_EQUIV_NO_COMPILE") == "1":                        # supplementary determinism check only; never used for evaluation
        from lerobot.configs.policies import PreTrainedConfig
        cfg = PreTrainedConfig.from_pretrained(ckpt)
        cfg.compile_model = False
        policy = PI05Policy.from_pretrained(ckpt, config=cfg)
    else:
        policy = PI05Policy.from_pretrained(ckpt)
    policy.eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": "cuda"}})
    noise = torch.randn(1, policy.config.chunk_size, policy.config.max_action_dim, generator=torch.Generator().manual_seed(7)).to("cuda")
    with torch.inference_mode():
        p = pre(batch())
        raw = policy.predict_action_chunk(p, noise=noise)
        act = post(raw)
    res = {"pre": {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in p.items()}, "raw_chunk": raw.detach().float().cpu(), "action_chunk": act.detach().float().cpu(),
           "config": {"input_features": {k: list(v.shape) for k, v in policy.config.input_features.items()}, "image_features": list(policy.config.image_features), "chunk_size": policy.config.chunk_size, "max_action_dim": policy.config.max_action_dim, "compile_model": policy.config.compile_model}}
    torch.save(res, out)
    print("saved", out, "action_chunk", tuple(res["action_chunk"].shape), "finite", bool(torch.isfinite(res["action_chunk"]).all()))


def compare(ref, *others):
    a = torch.load(ref, weights_only=False)
    print("reference", ref, "config", a["config"])
    for o in others:
        b = torch.load(o, weights_only=False)
        print("==", o, "config", b["config"])
        for k in sorted(a["pre"]):
            x, y = a["pre"][k], b["pre"].get(k)
            if torch.is_tensor(x):
                same = x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y)
                d = (x.double() - y.double()).abs() if x.shape == y.shape else None
                print(f"  pre {k}: shape {tuple(x.shape)} {x.dtype} bitwise_equal={same}" + ("" if same or d is None else f" max_abs={float(d.max()):.3e} mean_abs={float(d.mean()):.3e}"))
            else:
                print(f"  pre {k}: equal={x == y}")
        for k in ("raw_chunk", "action_chunk"):
            x, y = a[k], b[k]
            d = (x.double() - y.double()).abs()
            print(f"  {k}: shape {tuple(x.shape)} bitwise_equal={torch.equal(x, y)} max_abs={float(d.max()):.3e} mean_abs={float(d.mean()):.3e} max_abs_of_values={float(x.abs().max()):.3e}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "run":
        run(a[1], a[2])
    elif len(a) >= 3 and a[0] == "compare":
        compare(*a[1:])
    else:
        sys.exit(__doc__)
