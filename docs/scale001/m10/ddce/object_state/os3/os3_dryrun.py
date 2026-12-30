"""OS3 scorer dry run on a SYNTHETIC run folder (turn 134). No simulator data is read or written. Policy interpreter:
  CUDA_VISIBLE_DEVICES= ../external/scale001/policy-venv/bin/python -B docs/scale001/m10/ddce/object_state/os3/os3_dryrun.py <scratch_dir>
Builds the folder the launch would produce (schedule.json, renders/<partition>/, rt/, privileged/) with the synthetic scene of
os3_selftest.py at the schedule's angles, then runs the scorer's calibration and evaluation metrics against it with every output
path redirected into <scratch_dir>. Checks the plumbing only: every synthetic scene is the same flat drawing, unlike the simulator."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[5]))
import m10_os3 as O  # noqa: E402
import os3_score as S  # noqa: E402
import os3_selftest as T  # noqa: E402

BASE = [0.0, -0.65, 0.0, 0.707, 0.0, 0.0, 0.707]
STATE = [0.0] * 6 + [1.0] + [0.0] * 6 + [1.0]


def build(run):
    rows = O.schedule()
    (run / "rt").mkdir(parents=True)
    (run / "privileged").mkdir()
    (run / "schedule.json").write_text(json.dumps({"rows": rows}))
    cam = {"intrinsic_cv": T.K.tolist(), "extrinsic_cv": T.E.tolist()}
    for r in rows:
        d = run / "renders" / r["partition"]
        d.mkdir(parents=True, exist_ok=True)
        a = r["door_qpos"] or 0.0
        img = T.scene(a)[:, :, ::-1]                                  # BGR drawing -> RGB file, as the client writes
        for tag in ("reset", "hold"):
            Image.fromarray(np.ascontiguousarray(img)).save(d / f"r{r['row']:03d}_s{r['env_seed']}_{tag}_head_camera.jpg", quality=90)
        with open(d / "states.jsonl", "a") as f:
            f.write(json.dumps({"row": r["row"], "seed": r["env_seed"], "partition": r["partition"], "state_reset": STATE, "state_hold": STATE}) + "\n")
        n = r["row"]
        (run / "rt" / f"rt_open_microwave_seed{r['env_seed']}_ep{n:02d}.jsonl").write_text(
            json.dumps({"header": True, "robot_base_pose": {"left": BASE, "right": BASE}}) + "\n" + json.dumps({"step": 0, "cameras": {"head_camera": cam}}) + "\n")
        (run / "privileged" / f"priv_open_microwave_seed{r['env_seed']}_ep{n:02d}.jsonl").write_text(
            "".join(json.dumps({"step": k, "articulations": {"044_microwave": {"qpos": [a, 0.0, 0.0]}}}) + "\n" for k in (0, 1)))


def main(scratch):
    scratch = Path(scratch)
    run = scratch / "os3_render1"
    build(run)
    S.RUN, S.PARAMS, S.CAL_OUT, S.FROZEN = run, scratch / "params_os3.json", scratch / "calibration.json", scratch / "frozen.sha256"
    t = time.time()
    params, cal_gates = S.calibrate()
    cal_s = round(time.time() - t, 1)
    opened = sorted({Path(k).parent.name for k in S._IN})              # the partitions whose renders calibration decoded
    refused = S.freeze_refusal()
    data = S.rows("eval")
    m = S.metrics(S.answers(data, params))
    ref = S.metrics(S.answers(data, None, os1=True))
    print(json.dumps({"rows": len(O.schedule()), "calibration_s": cal_s, "chosen": params, "calibration_gates": cal_gates, "opened_by_calibration": opened, "evaluate_refused_because": refused,
                      "eval_metrics": {k: m[k] for k in ("n", "answered", "coverage", "balanced_accuracy_answered", "partial_recall_with_abstentions",
                                                         "false_open_all_not_open", "mae_rad", "abstentions", "gates")},
                      "os1_reference": {k: ref[k] for k in ("n", "answered", "coverage", "abstentions")},
                      "bootstrap_by_scene": S.bootstrap(S.answers(data, params), n=50)}, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
