#!/usr/bin/env python3
"""F017 policy server: v2_policy_server.py unchanged, except that the checkpoint is loaded with the F016 float32-expert
loader (v2_f016_fp32.load_fp32), the configuration of the F016 primary evaluation. Training environment's Python."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_f016_fp32 as F16  # noqa: E402
import v2_policy_server as PS  # noqa: E402

PS.load = F16.load_fp32

if __name__ == "__main__":
    PS.main()
