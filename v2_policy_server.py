#!/usr/bin/env python3
"""Policy inference server for closed-loop rollouts (training environment's Python). One request per line on stdin:
  {"op": "act", "state": [26 floats], "task": str, "images": {camera_key: base64 of HxWx3 uint8}, "shape": [H, W], "seed": int}
-> {"ok": true, "chunk": [[12 floats] x chunk_size], "inference_s": float}        (environment units, before the adapter)
  {"op": "close"}
The simulator runs in a different environment; observations cross the process boundary, privileged state never does."""
import base64
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_smolvla_eval import load, predict_chunk  # noqa: E402


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    policy, pre, post = load(sys.argv[1])
    proto.write(json.dumps({"ok": True, "ready": True, "chunk_size": int(policy.config.chunk_size)}) + "\n")
    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["op"] == "close":
                proto.write(json.dumps({"ok": True}) + "\n")
                break
            h, w = req["shape"]
            obs = {k: torch.from_numpy(np.frombuffer(base64.b64decode(v), np.uint8).reshape(h, w, 3).copy()).permute(2, 0, 1).float() / 255.0 for k, v in req["images"].items()}
            obs["observation.state"] = torch.tensor(req["state"], dtype=torch.float32)
            obs["task"] = req["task"]
            t0 = time.perf_counter()
            chunk = predict_chunk(policy, pre, post, obs, seed=int(req.get("seed", 0)))
            proto.write(json.dumps({"ok": True, "chunk": chunk.tolist(), "inference_s": time.perf_counter() - t0}) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")


if __name__ == "__main__":
    main()
