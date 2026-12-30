"""OS3 offline calibration and evaluation (PREPARED 2026-12-15, turn 134; never run on simulator data). TRUSTED SIDE: it joins
the estimator's answers with the privileged door angles. CPU only, policy interpreter (numpy, OpenCV):

  CUDA_VISIBLE_DEVICES= ../external/scale001/policy-venv/bin/python -B docs/scale001/m10/ddce/object_state/os3/os3_score.py calibrate
  CUDA_VISIBLE_DEVICES= ../external/scale001/policy-venv/bin/python -B docs/scale001/m10/ddce/object_state/os3/os3_score.py evaluate

calibrate  reads the calibration partition only (renders/cal, its rows of the privileged and sidecar records); writes
           params_os3.json, calibration.json and frozen.sha256. It never opens renders/eval.
evaluate   refuses unless frozen.sha256 matches the files and they are committed unchanged; then scores the evaluation
           partition once (PROTOCOL.md §6-§7) and writes results.json. The frozen OS1 estimator is run on the same rows as a reference."""
import itertools
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import os3_geo as G  # noqa: E402
from os3_geo import OS1  # noqa: E402  the frozen OS1 estimator module, params loaded unchanged
from scale001_m3_kin import Kinematics  # noqa: E402

RUN = ROOT.parent / "external/scale001/out/m4r1/os3_render1"
URDF = ROOT.parent / "external/scale001/m3/robot/arx5_description_isaac.urdf"
PARAMS, CAL_OUT, RESULTS, FROZEN = HERE / "params_os3.json", HERE / "calibration.json", HERE / "results.json", HERE / "frozen.sha256"
FROZEN_FILES = ["os3_geo.py", "os3_score.py", "protocol.json", "params_os3.json"]
CRIT = json.loads((HERE / "protocol.json").read_text())["criteria"]
VALID_TOL = 0.01                                               # rad: set vs measured, and change over the hold step


def _jl(p):
    return [json.loads(l) for l in open(p)]


def rows(partition):
    """Rows of one partition with deployable inputs and (separately) the trusted truth. Opens renders/<partition> only."""
    sched = [r for r in json.load(open(RUN / "schedule.json"))["rows"] if r["partition"] == partition]
    states = {r["row"]: r for r in _jl(RUN / "renders" / partition / "states.jsonl")}
    out = []
    for r in sched:
        n = r["row"]
        rt = _jl(next(RUN.glob(f"rt/rt_open_microwave_seed{r['env_seed']}_ep{n:02d}.jsonl")))
        pv = [j for j in _jl(next(RUN.glob(f"privileged/priv_open_microwave_seed{r['env_seed']}_ep{n:02d}.jsonl"))) if "step" in j]
        q = {j["step"]: j["articulations"]["044_microwave"]["qpos"][0] for j in pv}
        cam = rt[1]["cameras"]["head_camera"]
        out.append({**r, "img": str(RUN / "renders" / partition / f"r{n:03d}_s{r['env_seed']}_reset_head_camera.jpg"),
                    "K": np.asarray(cam["intrinsic_cv"], float), "E": np.asarray(cam["extrinsic_cv"], float), "base": rt[0]["robot_base_pose"]["left"],
                    "state": np.asarray(states[n]["state_reset"], float), "truth": {"set": r["door_qpos"], "measured": q.get(0), "after_hold": q.get(1)}})
    return out


def valid(r):
    t = r["truth"]
    return t["measured"] is not None and t["after_hold"] is not None and (r["door_qpos"] is None or abs(t["measured"] - r["door_qpos"]) <= VALID_TOL) \
        and abs(t["after_hold"] - t["measured"]) <= VALID_TOL


_IN = {}


def _inputs(r):
    """(kinematics, image, robot mask) of one row, read once."""
    if r["img"] not in _IN:
        kin, img = Kinematics(str(URDF), r["base"]), cv2.imread(r["img"])
        _IN[r["img"]] = (kin, img, OS1.robot_mask(kin, r["K"], r["E"], r["state"], img.shape[:2]))
    return _IN[r["img"]]


_EV = {}


def answers(data, p, os1=False):
    """[(row, truth angle, result)] for the valid angle rows; the reference row of each scene is its start frame. The image
    evidence depends on p["band"] and p["seg"] only, so it is computed once per row and pair and the decision is redone."""
    ref = {r["env_seed"]: r for r in data if r["role"] == "reference"}
    out = []
    for r in data:
        if r["role"] != "angle" or not valid(r):
            continue
        r0 = ref[r["env_seed"]]
        _, img0, rob0 = _inputs(r0)
        kin, img, rob = _inputs(r)
        if os1:
            res = OS1.estimate(img0, img, r["K"], r["E"], kin, r0["state"], r["state"])
        else:
            k = (r["img"], json.dumps(p["band"]), p["seg"])
            if k not in _EV:
                _EV[k] = G.evidence(img0, img, r["K"], r["E"], rob0, rob, p)
            res = G.decide(*_EV[k], p)
        out.append((r, r["truth"]["measured"], res))
    return out


def metrics(ans):
    n = len(ans)
    cls = ["closed", "partially_open", "open_enough"]
    truth = [G.label(t) for _, t, _ in ans]
    got = [a["value"]["quantity"] if a["value"] else None for _, _, a in ans]
    ang = [a["value"].get("angle_rad") if a["value"] else None for _, _, a in ans]
    answered = [g is not None for g in got]
    per = {}
    for c in cls:
        idx = [i for i in range(n) if truth[i] == c]
        aidx = [i for i in idx if answered[i]]
        per[c] = {"n": len(idx), "answered": len(aidx), "coverage": len(aidx) / len(idx) if idx else None,
                  "recall_answered": sum(got[i] == c for i in aidx) / len(aidx) if aidx else None,
                  "recall_with_abstentions": sum(got[i] == c for i in idx) / len(idx) if idx else None}
    notopen = [i for i in range(n) if truth[i] != "open_enough"]
    fo = [i for i in notopen if got[i] == "open_enough"]
    err = [abs(ang[i] - ans[i][1]) for i in range(n) if answered[i] and ang[i] is not None]
    bal = None if any(per[c]["recall_answered"] is None for c in cls) else float(np.mean([per[c]["recall_answered"] for c in cls]))
    near = {}
    for b, w in ((0.10, 0.05), (0.93, 0.07)):
        idx = [i for i in range(n) if abs(ans[i][1] - b) <= w + 1e-9]
        e = [abs(ang[i] - ans[i][1]) for i in idx if answered[i] and ang[i] is not None]
        near[str(b)] = {"n": len(idx), "coverage": sum(answered[i] for i in idx) / len(idx) if idx else None, "mae": float(np.mean(e)) if e else None,
                        "correct_answered": sum(answered[i] and got[i] == truth[i] for i in idx)}
    reasons = {}
    for _, _, a in ans:
        if a["value"] is None:
            reasons[a["reason"]] = reasons.get(a["reason"], 0) + 1
    m = {"n": n, "answered": sum(answered), "coverage": sum(answered) / n if n else None, "per_class": per, "balanced_accuracy_answered": bal,
         "partial_recall_with_abstentions": per["partially_open"]["recall_with_abstentions"],
         "false_open_all_not_open": len(fo) / len(notopen) if notopen else None,
         "false_open_answered_not_open": len(fo) / max(1, sum(answered[i] for i in notopen)), "mae_rad": float(np.mean(err)) if err else None,
         "abstentions": reasons, "near_boundaries": near}
    m["gates"] = gates(m)
    return m


def gates(m):
    c = CRIT
    g = {"G1_coverage": m["coverage"] is not None and m["coverage"] >= c["coverage_min"],
         "G2_per_class_coverage": all(v["coverage"] is not None and v["coverage"] >= c["per_class_coverage_min"] for v in m["per_class"].values()),
         "G3_balanced_accuracy": m["balanced_accuracy_answered"] is not None and m["balanced_accuracy_answered"] >= c["balanced_accuracy_min"],
         "G4_partial_recall": m["partial_recall_with_abstentions"] is not None and m["partial_recall_with_abstentions"] >= c["partial_recall_min"],
         "G5_false_open": m["false_open_all_not_open"] is not None and m["false_open_all_not_open"] <= c["false_open_max"],
         "G6_mae": m["mae_rad"] is not None and m["mae_rad"] <= c["mae_max_rad"]}
    return {**g, "all": all(g.values())}


def calibrate():
    data = rows("cal")
    best, table = None, []
    for combo in itertools.product(*G.SEARCH.values()):
        p = dict(zip(G.SEARCH, combo))
        m = metrics(answers(data, p))
        key = (sum(v for k, v in m["gates"].items() if k != "all"), m["balanced_accuracy_answered"] or 0, m["coverage"] or 0, -(m["mae_rad"] or 9))
        table.append({"params": p, "key": key})
        if best is None or key > best[0]:                       # strictly better only: ties keep the first in the fixed order
            best = (key, p, m)
    PARAMS.write_text(json.dumps(best[1], indent=1) + "\n")
    CAL_OUT.write_text(json.dumps({"partition": "cal", "scenes": sorted({r["env_seed"] for r in data}), "invalid_rows": [r["row"] for r in data if not valid(r)],
                                   "chosen": best[1], "metrics": best[2], "search_size": len(table)}, indent=1, default=str) + "\n")
    FROZEN.write_text("".join(f"{_sha(q)}  {f}\n" for f, q in _frozen_paths().items()))
    return best[1], best[2]["gates"]


def _sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _frozen_paths():
    return {f: PARAMS if f == "params_os3.json" else HERE / f for f in FROZEN_FILES}


def freeze_refusal():
    if not FROZEN.exists():
        return "no freeze"
    want = dict(reversed(x.split()) for x in FROZEN.read_text().splitlines() if x.strip())
    if sorted(want) != sorted(FROZEN_FILES) or any(_sha(_frozen_paths()[f]) != h for f, h in want.items()):
        return "the frozen files differ from frozen.sha256"
    paths = [str(q) for q in _frozen_paths().values()] + [str(FROZEN)]
    if subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", *paths], capture_output=True).returncode != 0 or \
            subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", *paths]).returncode != 0:
        return "the freeze is not committed unchanged"
    return None


def evaluate():
    why = freeze_refusal()
    if why:
        sys.exit(f"{why}; the evaluation partition was not opened")
    p = json.loads(PARAMS.read_text())
    data = rows("eval")
    ans, ref = answers(data, p), answers(data, None, os1=True)
    per_scene = {s: metrics([a for a in ans if a[0]["env_seed"] == s]) for s in sorted({a[0]["env_seed"] for a in ans})}
    per_model = {m: metrics([a for a in ans if a[0]["model"] == m]) for m in sorted({a[0]["model"] for a in ans})}
    out = {"partition": "eval", "params": p, "invalid_rows": [r["row"] for r in data if not valid(r)], "metrics": metrics(ans),
           "per_scene": per_scene, "per_model": per_model, "bootstrap_by_scene": bootstrap(ans), "os1_reference": metrics(ref),
           "rows": [{"row": r["row"], "seed": r["env_seed"], "model": r["model"], "truth": t, "answer": a["value"], "reason": a["reason"], "evidence": a["evidence"]} for r, t, a in ans]}
    n_eval = sum(r["role"] == "angle" for r in data)
    out["data_valid"] = len(out["invalid_rows"]) <= CRIT["invalid_rows_max_share"] * n_eval
    out["verdict"] = ("SUPPORTED" if out["metrics"]["gates"]["all"] else "NOT SUPPORTED") if out["data_valid"] else "NO VERDICT (data invalid)"
    RESULTS.write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out["verdict"], out["metrics"]["gates"]


def bootstrap(ans, n=2000, seed=0):
    """Scene-cluster bootstrap: scenes are resampled, not observations (the 182 observations are not independent)."""
    rng = np.random.default_rng(seed)
    scenes = sorted({a[0]["env_seed"] for a in ans})
    vals = {"coverage": [], "balanced_accuracy_answered": [], "mae_rad": [], "false_open_all_not_open": []}
    for _ in range(n):
        pick = rng.choice(scenes, len(scenes))
        m = metrics([a for s in pick for a in ans if a[0]["env_seed"] == s])
        for k in vals:
            if m[k] is not None:
                vals[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None for k, v in vals.items()}


if __name__ == "__main__":
    f = {"calibrate": calibrate, "evaluate": evaluate}.get((sys.argv[1:] or [""])[0])
    print(json.dumps(f(), default=str) if f else __doc__)
