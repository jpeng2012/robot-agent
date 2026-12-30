"""The M4 acquisition tool host (scale001_m4r1_toolhost.py, unchanged) with this experiment's own GPU ledger, so its GPU cap
counts this experiment only. Started by m10_e2e.py in the policy environment. Importing m10_e2e_stage1_launch gives the
simulator the GPU libraries of the loaded driver, as in Stage 1; block positions are logged beside each score as there
(trusted, never sent to the agent). A score that would run past the GPU cap has its simulator stopped: the tool host only
checks an estimate before it starts one."""
import os
import runpy
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_e2e_stage1_launch as S1  # noqa: E402
import scale001_m4r1_driver as DRV  # noqa: E402
import scale001_m4r1_scorer as SCR  # noqa: E402

DRV.LEDGER = os.environ["M10_E2E_GPU_LEDGER"]
CLOSE_S = 300                                                   # kept for the candidate's running call and the clean-up, which the ledger also counts
_init, _close = SCR.ScenePort.__init__, SCR.ScenePort.close


def started(self, *a, **k):
    left = float(os.environ["M4_ACQ_GPU_CAP_H"]) * 3600 - DRV.gpu_used_s() - CLOSE_S
    _init(self, *a, **k)
    self.limit = threading.Timer(left, lambda: subprocess.run(["docker", "rm", "-f", self.name], capture_output=True))
    self.limit.daemon = True
    self.limit.start()


def closed(self):
    self.limit.cancel()
    return _close(self)


if __name__ == "__main__":
    SCR.ScenePort.__init__, SCR.ScenePort.close, SCR.ScenePort.__call__ = started, closed, S1.observed
    runpy.run_path(str(ROOT / "scale001_m4r1_toolhost.py"), run_name="__main__")
