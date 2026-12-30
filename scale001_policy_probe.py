#!/usr/bin/env python3
"""SCALE001-M0: policy-only measurement (no simulator). Loads the checkpoint exactly as its card shows
(PI05Policy.from_pretrained + make_pre_post_processors from the same directory) and times predictions on a
synthetic batch shaped like the served observations after the card's rename map. Nothing is tuned.

  <policy-venv python> scale001_policy_probe.py <checkpoint_dir> <out.json>

Measured: load time; GPU memory after load; time of the first action-chunk prediction (includes compilation,
since the checkpoint's config enables torch.compile); time of five further chunk predictions (policy reset before
each, so each computes a fresh 50-step chunk); peak GPU memory; output shape and finiteness."""
import json
import sys
import time

import torch


def main(ckpt, out):
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.pi05 import PI05Policy
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    policy = PI05Policy.from_pretrained(ckpt)
    policy.eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": "cuda"}})
    torch.cuda.synchronize()
    rec = {"checkpoint": ckpt, "load_s": round(time.time() - t0, 2), "gpu_allocated_after_load_mib": round(torch.cuda.memory_allocated() / 2 ** 20), "gpu_reserved_after_load_mib": round(torch.cuda.memory_reserved() / 2 ** 20),
           "config": {k: getattr(policy.config, k) for k in ("chunk_size", "n_action_steps", "num_inference_steps", "compile_model", "compile_mode", "dtype", "image_resolution")}}
    g = torch.Generator().manual_seed(0)
    batch = {**{f"observation.images.{k}": torch.rand(1, 3, 240, 320, generator=g) for k in ("cam_high", "cam_left_wrist", "cam_right_wrist")},
             "observation.state": torch.zeros(1, 14), "task": ["turn switch"]}
    times = []
    for i in range(6):
        policy.reset()
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.inference_mode():
            a = post(policy.select_action(pre(dict(batch))))
        torch.cuda.synchronize()
        times.append(round(time.perf_counter() - t, 3))
        if i == 0:
            rec["first_action_shape"], rec["first_action_finite"] = list(a.shape), bool(torch.isfinite(a).all())
    rec.update(first_chunk_s=times[0], later_chunks_s=times[1:], gpu_peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20), gpu_peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2 ** 20))
    json.dump(rec, open(out, "w"), indent=1, default=str)
    print(json.dumps(rec, default=str))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
