#!/usr/bin/env python3
"""SCALE001-M3 acquisition-side cases, evidence and candidate tests. Reuses the M3 harness unchanged
(scale001_eval_recorder_m3.py through external/scale001/run_m3.sh, plan-entry keys "replay" and
"stop_after_capability"); nothing here runs a second simulator path.

A CASE is one failing arm-A episode of M2 in an ACQUISITION scene (5 scenes, docs/scale001/m3/partitions.json) and
its FIRST oracle-violated trigger. A test replays the recorded M2 actions of that episode on its scene up to the
trigger step (no policy actions; the replay is approximate, median object deviation about 1 mm in M2 A1), then the
candidate takes control as in arm E, then pi0.5 continues after the handoff. The episode is ended N steps after the
capability's last invocation (or at the 1200-step limit). Frozen admissibility rule (as in M2 A1): a case result is
used only if the replayed episode reaches the case's trigger step with an oracle-violated candidate (so the capability
was invoked there).

  python scale001_m3_acq.py cases <out.json>
  python scale001_m3_acq.py evidence <cases.json> <label> <evidence_dir>      abstain probe; history + trigger obs per case
  python scale001_m3_acq.py test <cases.json> <candidate.py> <label> <case_id,...> [stop_after=150]

Results returned to the coding agent: per case the official success flag seen by the end, the invocation log
(statuses, evidence strings, rejections, steps, compute), the admissibility flag, and a contact sheet of head-camera
frames. Never: object or fixture poses, contact, the oracle's values beyond admissibility, or privileged records."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXT = Path("/home/user/workspace/robot_policy/external/scale001")
M2 = EXT / "out/m2"
ACQ_SCENES = (3109, 3114, 3119, 3108, 3107)
MANIFEST = ROOT / "docs/scale001/m3/instructions_m3.json"
CFG_BASE = {"task": "hanging_mug", "relation": "engaged", "release_index_n": 2, "settle_window": 20, "persist": 5, "max_interventions": 2, "episode_steps": 1200}


def cases(out):
    rows = []
    for sc in ACQ_SCENES:
        for l in open(M2 / f"m2_hanging_mug_{sc}/record/episodes.jsonl"):
            e = json.loads(l)
            if e["plan"].get("arm") != "A" or e["success_signal_seen"]:
                continue
            v = [c for c in e["trigger_candidates"] if c["oracle"]["status"] == "violated"]
            if not v:
                continue
            rows.append({"case": f"{sc}_{e['plan']['policy_seed']}", "env_seed": sc, "policy_seed": e["plan"]["policy_seed"], "trigger_step": v[0]["trigger_step"],
                         "release_step": v[0]["release_step"], "steps": str(M2 / f"m2_hanging_mug_{sc}/record/ep{e['episode']:02d}_seed{sc}/steps.jsonl"),
                         "m2_steps": e["steps"], "m2_success": e["success_signal_seen"]})
    json.dump({"rule": "M2 arm-A episodes of the acquisition scenes without a success signal; first oracle-violated trigger", "cases": rows}, open(out, "w"), indent=1)
    print(f"{len(rows)} cases -> {out}")


def _run(label, plan, cfg_extra):
    o = EXT / "out/m3" / label
    if o.exists():
        raise SystemExit(f"{o} exists; labels are never reused")
    cfg = {**CFG_BASE, "priv_dir": str(o / "privileged"), "rt_dir": str(o / "rt"), "cap_work_dir": str(o / "cap"), **cfg_extra}
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "MANIFEST": str(MANIFEST), "M1B2B_PLAN": json.dumps(plan), "M3_CFG": json.dumps(cfg), "M1B2_INTEGRITY": "0"}
    t = time.time()
    p = subprocess.run([str(EXT / "run_m3.sh"), label, "hanging_mug", str(plan[0]["env_seed"]), str(len(plan))], env=env, capture_output=True, text=True, cwd=str(EXT))
    wall = round(time.time() - t, 1)
    with open(EXT / "out/m3/gpu_wall_ledger.jsonl", "a") as f:
        f.write(json.dumps({"label": label, "episodes": len(plan), "wall_s": wall, "kind": "acquisition", "t": time.time()}) + "\n")
    eps = [json.loads(l) for l in open(o / "record/episodes.jsonl")] if (o / "record/episodes.jsonl").exists() else []
    return o, eps, wall, p.stdout[-400:]


def _plan(cs, capability, stop_after):
    return [{"env_seed": c["env_seed"], "policy_seed": c["policy_seed"], "arm": "E", "rollout": c["case"], "capability": str(capability),
             "replay": {"steps": c["steps"], "until": c["trigger_step"]}, "stop_after_capability": stop_after} for c in cs]


def _admissible(ep, case):
    """Frozen rule: the replayed episode reaches the case's trigger step with an oracle-violated candidate that was acted on."""
    return any(c["trigger_step"] == case["trigger_step"] and c["oracle"]["status"] == "violated" and c["acted"] for c in ep["trigger_candidates"])


def evidence(cases_json, label, ev_dir):
    cs = json.load(open(cases_json))["cases"]
    probe = EXT / "out/m3/probes/abstain.py"
    o, eps, wall, tail = _run(label, _plan(cs, probe, 0), {"capability_source": str(probe)})
    ev = Path(ev_dir)
    ev.mkdir(parents=True, exist_ok=True)
    idx = []
    for c, e in zip(cs, eps):
        d = ev / c["case"]
        d.mkdir(exist_ok=True)
        w = o / "cap" / f"ep{e['episode']:02d}_seed{c['env_seed']}" / "obs"
        shutil.copy(w / "history.npz", d / "history.npz")
        shutil.copy(w / "obs.npz", d / "trigger_obs.npz")
        idx.append({"case": c["case"], "trigger_step": c["trigger_step"], "admissible": _admissible(e, c), "replay_steps": e["steps"]})
    json.dump({"label": label, "wall_s": wall, "cases": idx}, open(ev / "index.json", "w"), indent=1)
    print(json.dumps(idx, indent=1))


def _sheet(o, ep, c, out_png):
    from PIL import Image
    d = o / "record" / f"ep{ep['episode']:02d}_seed{c['env_seed']}" / "frames"
    fs = sorted(f for f in os.listdir(d) if f.endswith("_head_camera.jpg") and f[1:5].isdigit() and int(f[1:5]) >= c["trigger_step"] - 10)
    fs = fs[:: max(1, len(fs) // 12)][:12] + [f for f in os.listdir(d) if "_last_head" in f][:1]
    ims = [Image.open(d / f) for f in fs]
    if not ims:
        return None
    w, h = ims[0].size
    sheet = Image.new("RGB", (w * 4, h * ((len(ims) + 3) // 4)))
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % 4) * w, (i // 4) * h))
    sheet.save(out_png)
    return [f.split("_")[0] for f in fs]


def test(cases_json, candidate, label, ids, stop_after=150):
    cs = {c["case"]: c for c in json.load(open(cases_json))["cases"]}
    sel = [cs[i] for i in ids.split(",")]
    o, eps, wall, tail = _run(label, _plan(sel, Path(candidate).resolve(), int(stop_after)), {"capability_source": str(Path(candidate).resolve())})
    res = []
    for c, e in zip(sel, eps):
        inv = e["capability"]["invocations"]
        res.append({"case": c["case"], "admissible": _admissible(e, c), "success": e["success_signal_seen"], "steps": e["steps"], "closed_by": e["closed_by"],
                    "steps_under_capability": e["capability"]["steps_under_capability"],
                    "invocations": [{k: i.get(k) for k in ("start_step", "end", "detail", "steps", "calls", "compute_s", "decisions")} for i in inv],
                    "sheet": str(o / f"sheet_{c['case']}.png"), "sheet_steps": _sheet(o, e, c, o / f"sheet_{c['case']}.png")})
    missing = [c["case"] for c in sel[len(eps):]]
    out = {"label": label, "wall_s": wall, "results": res, "not_run": missing, "runner_tail": tail if missing else ""}
    json.dump(out, open(o / "acq_result.json", "w"), indent=1)
    print(json.dumps(out, indent=1)[:20000])
    return out


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"cases": cases, "evidence": evidence, "test": test}[cmd](*a)
