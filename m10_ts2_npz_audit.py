#!/usr/bin/env python3
"""SCALE001-M10 turn_switch S2: provenance audit of the agent folder's runtime input files (turn 82; TRUSTED SIDE; CPU, policy
environment). Not a general leak detector: it checks the two file kinds the frozen runtime writes (scale001_m3_runtime
.history_record -> history.npz, .observation_record -> trigger_obs.npz) for each S2 case against the sources those functions
declare, value by value:

  history  trace/step, trace/action      = the recorded prefix actions 1..100 the frozen recorder replayed (panel/prefix)
           trace/joint_cmd               = the observation state the policy received after each step (the recorder's steps.jsonl
                                           "state"; it differs from the action only where the environment reports the gripper)
           gripper_events                = the gripper transitions of those actions (recomputed here)
           robot/base_pose               = the sidecar header's robot base pose (left); identical in every case
           robot/bounds_lo|hi, max_arm_step_rad, min_tcp_z_m, urdf = the runtime's frozen BOUNDS and sandbox path
           trigger/*                     = step 100, release index 1, first call
           instruction                   = the episode's instruction (S1's generated file, as the policy received it)
  obs      step, instruction, joint_cmd (state at step 100), last_action (action of step 100) = as above
           joint_measured, gripper_cmd, gripper_measured, finger_m, tcp_pose/*, cameras/*  = the runtime sidecar line of
                                           step 100 (scale001_m3_sidecar: robot-side quantities only), equal value by value
           images/*                      = 240x320x3 uint8 policy camera images (shape and type only)
Every key must belong to one of these sources (no other key), and no integer-valued entry anywhere may equal a hidden number
(scene seeds 14000-14019, the reserved block 14100-14139, the S0 pool 3100-3119).

  policy-venv/bin/python -B m10_ts2_npz_audit.py [agent_dir] [prep_run_dir]        prints JSON; exit 1 on any finding"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_ts2_panel as P  # noqa: E402
import m10_ts_s1 as TS  # noqa: E402
import scale001_m3_runtime as RT  # noqa: E402

CAMS = ("head_camera", "left_camera", "right_camera")
HIST_KEYS = {"instruction", "robot/base_pose", "robot/urdf", "robot/bounds_lo", "robot/bounds_hi", "robot/max_arm_step_rad", "robot/min_tcp_z_m",
             "trace/step", "trace/action", "trace/joint_cmd", "gripper_events/step", "gripper_events/arm", "gripper_events/to",
             "trigger/trigger_step", "trigger/release_step", "trigger/release_index", "trigger/invocation", "frames"}
OBS_KEYS = ({"step", "instruction", "joint_cmd", "joint_measured", "gripper_cmd", "gripper_measured", "finger_m", "tcp_pose/left", "tcp_pose/right", "last_action"}
            | {f"images/{c}" for c in CAMS} | {f"cameras/{c}/{m}" for c in CAMS for m in ("K", "E", "cam2world_gl")})


def _close(a, b, tol=1e-6):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.allclose(a, b, atol=tol, rtol=0))


def _hidden_ints(z):
    out = []
    for k in z.files:
        v = z[k]
        if v.dtype.kind in "iuf" and v.size:
            f = v.astype(np.float64).ravel()
            ints = f[np.isfinite(f) & (f == np.round(f))].astype(np.int64)
            hit = sorted({int(x) for x in ints if int(x) in P.HIDDEN})
            if hit:
                out.append(f"{k}: hidden value(s) {hit[:5]}")
        elif v.dtype.kind == "U":
            for x in np.atleast_1d(v).tolist():
                out += [f"{k}: hidden number {h} in text" for h in P.HIDDEN if str(h) in str(x)]
    return out


def audit_case(case, item, agent, run, instr, prefix=None):
    bad, d = [], Path(agent) / case
    h, o = np.load(d / "history.npz", allow_pickle=False), np.load(d / "trigger_obs.npz", allow_pickle=False)
    bad += [f"history.npz: key {k!r} has no declared source" for k in sorted(set(h.files) - HIST_KEYS)]
    bad += [f"trigger_obs.npz: key {k!r} has no declared source" for k in sorted(set(o.files) - OBS_KEYS)]
    bad += [f"{n}: hidden-number scan: {x}" for n, z in (("history.npz", h), ("trigger_obs.npz", o)) for x in _hidden_ints(z)]
    pre = [json.loads(x) for x in open(Path(prefix or P.PREFIX) / f"{case}.jsonl")]
    acts = np.asarray([r["action"] for r in pre], dtype=np.float64)
    if list(h["trace/step"]) != list(range(1, SC_T + 1)):
        bad.append(f"history trace/step is not 1..{SC_T}")
    if not _close(h["trace/action"], acts, 1e-5):
        bad.append("history trace/action differs from the recorded prefix")
    rec = {r["step"]: r for r in (json.loads(x) for x in open(Path(run) / "record" / f"ep{item['ep']:02d}_seed{item['seed']}" / "steps.jsonl")) if "state" in r}
    states = np.asarray([rec[s]["state"] for s in range(1, SC_T + 1)], dtype=np.float64)
    if not _close(h["trace/joint_cmd"], states, 1e-6):
        bad.append("history trace/joint_cmd differs from the observation states the policy received")
    ev = [(s + 1, arm, to) for s in range(1, SC_T) for arm, j in (("left", 6), ("right", 13))
          if (acts[s - 1, j] >= 0.5) != (acts[s, j] >= 0.5) for to in ["open" if acts[s, j] >= 0.5 else "closed"]]
    got = list(zip(h["gripper_events/step"].tolist(), h["gripper_events/arm"].tolist(), h["gripper_events/to"].tolist())) if "gripper_events/step" in h.files else []
    gripper_ok = [e[1:] for e in got] == [e[1:] for e in ev] and all(abs(a[0] - b[0]) <= 1 for a, b in zip(got, ev))
    if not gripper_ok:
        bad.append(f"history gripper_events {got[:4]} differ from the prefix's gripper transitions {ev[:4]}")
    rt = [json.loads(x) for x in open(Path(run) / "rt" / f"rt_{TS.TASK}_seed{item['seed']}_ep{item['ep']:02d}.jsonl")]
    hdr, line = rt[0], next(r for r in rt[1:] if r["step"] == SC_T)
    for k, want in (("robot/base_pose", hdr["robot_base_pose"]["left"]), ("robot/bounds_lo", RT.BOUNDS["lo"]), ("robot/bounds_hi", RT.BOUNDS["hi"]),
                    ("robot/max_arm_step_rad", RT.BOUNDS["max_arm_step_rad"]), ("robot/min_tcp_z_m", RT.BOUNDS["min_tcp_z_m"])):
        if not _close(h[k], want):
            bad.append(f"history {k} differs from its source")
    if str(h["robot/urdf"]) != "/sandbox/lib/robot.urdf" or str(h["frames"]) not in ("[]", "None") and h["frames"].size:
        bad.append("history robot/urdf or frames unexpected")
    trig = {k.split("/")[1]: int(h[k]) for k in h.files if k.startswith("trigger/")}
    if trig != {"trigger_step": SC_T, "release_step": SC_T, "release_index": 1, "invocation": 1}:
        bad.append(f"history trigger {trig}")
    want_instr = instr[f"{TS.TASK}|{item['seed']}"]["instruction"]
    if str(h["instruction"]) != want_instr or str(o["instruction"]) != want_instr:
        bad.append("instruction differs from the episode's instruction")
    if int(o["step"]) != SC_T or not _close(o["joint_cmd"], states[-1], 1e-6) or not _close(o["last_action"], acts[-1], 1e-5):
        bad.append("trigger_obs step / joint_cmd / last_action differ from step 100 of the prefix")
    for k, want in (("joint_measured", line["qpos_measured"]), ("gripper_cmd", line["gripper_cmd"]), ("gripper_measured", line["gripper_measured"]),
                    ("finger_m", line["finger_m"]), ("tcp_pose/left", line["tcp_pose"]["left"]), ("tcp_pose/right", line["tcp_pose"]["right"]),
                    *[(f"cameras/{c}/{m}", line["cameras"][c][s]) for c in CAMS for m, s in (("K", "intrinsic_cv"), ("E", "extrinsic_cv"), ("cam2world_gl", "cam2world_gl"))]):
        if not _close(o[k], want):
            bad.append(f"trigger_obs {k} differs from the runtime sidecar line of step {SC_T}")
    for c in CAMS:
        im = o[f"images/{c}"]
        if im.dtype != np.uint8 or im.shape != (240, 320, 3):
            bad.append(f"trigger_obs images/{c}: {im.dtype} {im.shape}")
    return {"case": case, "history_keys": len(h.files), "obs_keys": len(o.files), "gripper_events": len(got), "findings": bad,
            "base_pose": np.asarray(h["robot/base_pose"]).round(6).tolist()}


SC_T = 100


def audit(agent=P.AGENT, run=None):
    run = Path(run or P.RUNS / P.PREP_LABEL)
    items = {i["opaque"]: i for i in P.load()["items"]}
    eps = {e["plan"]["situation"]: e["episode"] for e in (json.loads(x) for x in open(run / "record/episodes.jsonl"))}
    instr = json.loads(TS.INSTR.read_text())["pairs"]
    idx = json.loads((Path(agent) / "index.json").read_text())["cases"]
    rows = [audit_case(c["case"], {**items[c["case"]], "ep": eps[c["case"]]}, agent, run, instr) for c in idx if c["offline_check_inputs"]]
    same_base = len({json.dumps(r.pop("base_pose")) for r in rows}) <= 1
    out = {"cases_audited": [r["case"] for r in rows], "cases_without_inputs": [c["case"] for c in idx if not c["offline_check_inputs"]], "rows": rows,
           "base_pose_identical_across_cases": same_base, "findings": sum(len(r["findings"]) for r in rows) + (not same_base)}
    return out


def audit_x(scoring, prep2_run, agent=None):
    """Amendment 1: the expanded agent folder; each case is checked against its own matched baseline run (ts2_prep by its
    earlier name for the 8 earlier situations, ts2_prep2 for the added ones) and the expanded prefix files."""
    agent, runs = Path(agent or P.XAGENT), {P.PREP_LABEL: P.RUNS / P.PREP_LABEL, P.PREP2_LABEL: Path(prep2_run)}
    instr = json.loads(TS.INSTR.read_text())["pairs"]
    idx = {c["case"]: c for c in json.loads((agent / "index.json").read_text())["cases"]}
    rows = []
    for i in scoring:
        if not idx[i["opaque"]]["offline_check_inputs"]:
            continue
        run = runs[i["baseline_run"]]
        name = i["opaque"] if i["added"] else i["prep_case"]
        ep = next(json.loads(x)["episode"] for x in open(run / "record/episodes.jsonl") if json.loads(x)["plan"]["situation"] == name)
        rows.append(audit_case(i["opaque"], {**i, "ep": ep}, agent, run, instr, prefix=P.XPREFIX))
    same_base = len({json.dumps(r.pop("base_pose")) for r in rows}) <= 1
    return {"cases_audited": [r["case"] for r in rows], "rows": rows, "base_pose_identical_across_cases": same_base,
            "findings": sum(len(r["findings"]) for r in rows) + (not same_base)}


if __name__ == "__main__":
    a = sys.argv[1:]
    r = audit(*(a[:1] or [P.AGENT]), *(a[1:2] or [None]))
    print(json.dumps(r, indent=1))
    sys.exit(1 if r["findings"] else 0)
