#!/usr/bin/env python3
"""SCALE001-M10 end-to-end stacking experiment: start m10_e2e_stage1.run() (pinned, unchanged) with two additions. TRUSTED SIDE.

  policy-venv/bin/python -B m10_e2e_stage1_launch.py

1. GPU libraries. After the reboot of 2026-12-10 the loaded driver is 595.112.07; the container's private copy
   (external/scale001/nvlibs) is 595.99.02 and is refused by it. The container gets a copy of the host's own 595.112.07
   libraries from a separate folder; nvlibs, the mounts' mode, the runtime, the network and every guard stay as they are.
2. Observation only: every privileged label reply the scorer asks for anyway is also written to <label>/labels.jsonl, with
   block heights (the scorer's own record keeps no height). Nothing is added to what the simulator or the program is sent."""
import json
import sys

import m10_e2e_stage1 as S
import scale001_m4r1_driver as DRV
import scale001_m4r1_scorer as SCR

OLD, NEW = f"{DRV.S}/nvlibs:/nvlibs:ro", f"{DRV.S}/nvlibs-595.112.07:/nvlibs:ro"
DRV.GPU_DOCKER[DRV.GPU_DOCKER.index(OLD)] = NEW
_call = SCR.ScenePort.__call__


def observed(self, **req):
    r = _call(self, **req)
    if req.get("op") == "construct":
        self.item = req["item"]["id"]
    elif req.get("op") == "labels":
        with open(self.dir / "labels.jsonl", "a") as f:
            f.write(json.dumps({"id": self.item, **{k: r[k] for k in ("blocks", "b2_on_b1", "b3_on_b2")}}) + "\n")
    return r


if __name__ == "__main__":
    SCR.ScenePort.__call__ = observed
    print(json.dumps(S.run(), indent=1), file=sys.stderr)
