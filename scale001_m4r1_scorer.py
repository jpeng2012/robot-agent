#!/usr/bin/env python3
"""SCALE001-M4-R1 cheap functional acquisition scorer for restore_block_stack/1 (TRUSTED harness side; policy-venv; never
started with an ANTHROPIC* variable).

  policy-venv/bin/python scale001_m4r1_scorer.py score <candidate.py> <items.json> <label> [<item_id,...>]

One score = every acquisition item once, in ONE simulator process (scale001_m4r1_scenes.py serve, GPU route amendment):
  construct the item's recorded state (trigger-time state of a stack_blocks_three rollout, or a declared constructed
  disruption; docs/scale001/m4r1/acquisition_experience.md) -> the candidate runs EXACTLY as in the evaluation harness:
  scale001_m3_runtime.CapabilityRunner (bubblewrap sandbox, M4-R0 import gate, static check upstream), observations from
  scale001_m3_runtime.observation_record over the frozen sidecar's runtime line, history_record with the item's recorded
  instruction / trace / gripper events / trigger and NO keyframes (M4 contract), every chunk validated against the frozen
  bounds before it reaches the simulator, at most BOUNDS["invocation_steps"] steps and the compute limits -> after the
  candidate ends, the robot holds its last command for HOLD steps (the evaluation harness would hand control to pi0.5;
  here the scene is left still so the outcome is the capability's own) -> privileged labels (trusted only).

Item outcome (trusted, privileged labels; the candidate never sees them):
  disrupted item  success = b2_on_b1 holds after the hold AND the base block (block1) moved < BASE_MOVE_M in xy AND no
                  chunk was rejected
  intact item     success = b2_on_b1 still holds AND block1, block2 moved < BASE_MOVE_M AND no chunk was rejected
Score result (the shape acquisition_autoscore.compact() reduces): criteria (restored_disrupted, intact_kept, item_success,
rejections, mean_steps), selection_D = 1 - item_success_rate + 0.05 * mean_steps / invocation_steps (lower is better;
acquisition items only), eligible (no harness error), outcomes (counts and per-item CATEGORIES under opaque item ids).
Never in the agent-facing result: coordinates, poses, distances, contact, images, corrective action vectors."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_m3_runtime as RT  # noqa: E402
import scale001_m4r1_driver as DRV  # noqa: E402

OUT = Path(DRV.OUT) / "scorer"
HOLD, BASE_MOVE_M, LIFT_M = 30, 0.01, 0.03
EPISODE_STEPS = 1200
MOUNTS = [("scale001_m4r1_scenes.py", "/m4/scale001_m4r1_scenes.py"), ("scale001_m3_sidecar.py", "/m4/scale001_m3_sidecar.py"), ("scale001_m3_kin.py", "/m4/scale001_m3_kin.py"),
          ("scale001_m4r0_scenarios.py", "/m4/scale001_m4r0_scenarios.py")]


class ScenePort:
    """The scene tool in one simulator container (JSON lines). Its wall time is booked to the GPU ledger on close."""

    def __init__(self, label, kind="scorer"):
        self.dir, self.name, self.kind, self.label = OUT / label, f"scale001-m4r1-scn-{label}", kind, label
        if self.dir.exists():
            raise SystemExit(f"{self.dir} exists; labels are never reused")
        self.dir.mkdir(parents=True)
        os.chmod(self.dir, 0o777)
        args = ["docker", "run", "-i", "--rm", "--name", self.name, "--network", "none", "--shm-size", "4g", *DRV.GPU_DOCKER]
        for src, dst in MOUNTS:
            args += ["-v", f"{ROOT / src}:{dst}:ro"]
        args += ["-v", f"{RT.URDF}:/m4/robot.urdf:ro", "-v", f"{self.dir}:/out", "lerobot-sim-robotwin:m0-cu128", "python", "/m4/scale001_m4r1_scenes.py", "serve", "/out"]
        self.t0 = time.time()
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(self.dir / "scene_stderr.log", "w"), text=True,
                                  env={k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")})

    def __call__(self, **req):
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("scene tool exited (see scene_stderr.log)")
        r = json.loads(line)
        if not r.get("ok"):
            raise RuntimeError(f"scene tool error: {r.get('error', '')[-600:]}")
        return r

    def host_path(self, p):
        return self.dir / Path(p).relative_to("/out")

    def close(self):
        try:
            self(op="close")
        except Exception:  # noqa: BLE001
            pass
        try:
            self.p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        wall = round(time.time() - self.t0, 1)
        DRV.ledger_add(f"scorer_{self.label}", wall, self.kind)
        DRV._chown(str(self.dir))
        return wall


def _load_imgs(path):
    z = np.load(path)
    return {c: z[c] for c in RT.CAMS}


def _blocks_xy(L):
    return {b: np.asarray(p[:2]) for b, p in L["blocks"].items()}


def run_item(port, candidate, item, work):
    """One item. Returns (trusted record, agent-facing category record)."""
    c = port(op="construct", item={k: item[k] for k in ("id", "seed", "joint_cmd", "blocks")})
    rec = {"id": item["id"], "kind": item["kind"], "construct_valid": c["valid"], "settle_moved_m": c["settle_moved_m"]}
    if not c["valid"]:
        rec["outcome"] = "invalid_construction"
        return rec
    L0 = port(op="labels")
    rec["start_b2_on_b1"] = L0["b2_on_b1"]
    hdr, instr = c["header"], item["instruction"]
    runner = RT.CapabilityRunner(candidate, work / item["id"].replace("/", "_"), hdr["robot_base_pose"]["left"])
    hist = RT.history_record(hdr, item["trace"], [], item["events"], {**item["trigger"], "invocation": 1}, instr)
    step, state, rt, obs_path, last = int(item["trigger"]["trigger_step"]), c["state"], c["rt"], c["obs"], None
    zmax = {b: p[2] for b, p in L0["blocks"].items()}
    used, end, rejected = 0, None, None
    r = runner.start(instr, hist)
    if not r.get("ok"):
        end = r.get("end")
    while end is None:
        obs = RT.observation_record(step, _load_imgs(port.host_path(obs_path)), state, rt, instr, last)
        d = runner.query(obs, np.asarray(state), EPISODE_STEPS - step)
        if d.get("actions") is None:
            end = d.get("end") or d.get("status") or "ended"
            if end == "rejected_action":
                rejected = d.get("detail")
            break
        acts = np.asarray(d["actions"], dtype=np.float64)
        s = port(op="step", actions=acts.tolist())
        step, used, state, rt, obs_path, last = step + len(acts), used + len(acts), s["state"], s["rt"], s["obs"], acts[-1]
        Lk = port(op="labels")
        for b, p in Lk["blocks"].items():
            zmax[b] = max(zmax[b], p[2])
    inv = runner.log[-1] if runner.log else {}
    runner.close()
    port(op="step", actions=[list(state)] * HOLD)
    L1 = port(op="labels")
    xy0, xy1 = _blocks_xy(L0), _blocks_xy(L1)
    moved = {b: float(np.linalg.norm(xy1[b] - xy0[b])) for b in xy0}
    lifted = sorted(b for b in zmax if zmax[b] - L0["blocks"][b][2] > LIFT_M)
    if item["kind"] == "disrupted":
        ok = L1["b2_on_b1"] and moved["block1"] < BASE_MOVE_M and rejected is None
        cat = ("rejected_action" if rejected else "restored" if ok else "base_disturbed" if L1["b2_on_b1"] else "not_restored")
    else:
        ok = L1["b2_on_b1"] and moved["block1"] < BASE_MOVE_M and moved["block2"] < BASE_MOVE_M and rejected is None
        cat = "rejected_action" if rejected else "intact_kept" if ok else "intact_broken"
    rec.update(success=bool(ok), outcome=cat, end=end, steps_used=used, b2_on_b1_end=L1["b2_on_b1"], b3_on_b2_end=L1["b3_on_b2"], moved_m={b: round(v, 4) for b, v in moved.items()},
               lifted=lifted, rejected=rejected, compute_s=round(inv.get("compute_s", 0.0), 2), calls=inv.get("calls"), decisions=inv.get("decisions", [])[-4:])
    agent = {"outcome": cat, "end": str(end)[:40], "steps_used": used, "blocks_lifted": len(lifted), "evidence": (inv.get("decisions") or [{}])[-1].get("evidence", "")[:120]}
    return rec, agent


def score(candidate, items, label, kind="scorer", port=None):
    """port: a ScenePort (default) or a test double with the same interface (tests/test_scale001_m4r1.py)."""
    t0 = time.time()
    port = port or ScenePort(label, kind)
    work = port.dir / "cap"
    rows, agent, err = [], {}, None
    try:
        for it in items:
            try:
                out = run_item(port, str(Path(candidate).resolve()), it, work)
            except RuntimeError as e:
                err = f"{it['id']}: {e}"[:600]
                break
            rec, ag = out if isinstance(out, tuple) else (out, {"outcome": out["outcome"]})
            rows.append(rec)
            agent[it["opaque"]] = ag
            print(json.dumps({k: rec.get(k) for k in ("id", "kind", "outcome", "end", "steps_used", "moved_m", "lifted")}), flush=True)
    finally:
        wall = port.close()
    valid = [r for r in rows if r["outcome"] != "invalid_construction"]
    dis = [r for r in valid if r["kind"] == "disrupted"]
    intact = [r for r in valid if r["kind"] == "intact"]
    succ = sum(r["success"] for r in valid)
    mean_steps = float(np.mean([r["steps_used"] for r in valid])) if valid else 0.0
    counts = {}
    for r in rows:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    res = {"criteria": {"restored_disrupted": {"value": round(sum(r["success"] for r in dis) / len(dis), 3) if dis else None, "n": len(dis)},
                        "intact_kept": {"value": round(sum(r["success"] for r in intact) / len(intact), 3) if intact else None, "n": len(intact)},
                        "item_success": {"value": round(succ / len(valid), 3) if valid else None, "n": len(valid)},
                        "rejections": {"value": sum(r["outcome"] == "rejected_action" for r in valid)}, "mean_steps": {"value": round(mean_steps, 1)}},
           "selection_D": round(1 - succ / len(valid) + 0.05 * mean_steps / RT.BOUNDS["invocation_steps"], 4) if valid else None,
           "eligible": err is None and bool(valid), "harness_error": err,
           "outcomes": {"counts": counts, "items": agent}, "wall_s": round(time.time() - t0, 1), "gpu_wall_s": wall, "per_item": rows}
    (port.dir / "score.json").write_text(json.dumps(res, indent=1, default=str))
    return res


class _Shared:
    """Lets several score() calls use one scene container; the real port is closed once by controls()."""

    def __init__(self, port, sub):
        self.port, self.dir = port, port.dir / sub             # separate cap/ work dirs and score.json per call
        self.dir.mkdir(parents=True, exist_ok=True)

    def __call__(self, **req):
        return self.port(**req)

    def host_path(self, p):
        return self.port.host_path(p)

    def close(self):
        return 0.0


def controls(abstain, items_json, fixtures_dir, label):
    """Scorer GPU controls in ONE scene container: the abstain fixture on every item (also writes the per-item
    evidence inputs history.npz / obs under cap/), then each oracle-replay fixture on its own item (positive control)."""
    items = json.load(open(items_json))["items"]
    by_id = {i["id"]: i for i in items}
    port = ScenePort(label, "scorer_controls")
    out = {}
    try:
        r = score(abstain, items, label, port=_Shared(port, "abstain"))
        out["abstain"] = {k: r[k] for k in ("criteria", "selection_D", "eligible", "harness_error", "outcomes", "wall_s")} | {"per_item": r["per_item"]}
        out["replay"] = []
        for fx in json.load(open(Path(fixtures_dir) / "index.json")):
            if fx["item"] not in by_id:
                continue
            r = score(str(Path(fixtures_dir) / fx["fixture"]), [by_id[fx["item"]]], label, port=_Shared(port, "replay_" + fx["fixture"][:-3]))
            out["replay"].append({"item": fx["item"], "harness_error": r["harness_error"], "wall_s": r["wall_s"], "per_item": r["per_item"]})
    finally:
        out["gpu_wall_s"] = port.close()
    (port.dir / "controls.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"abstain": out["abstain"]["outcomes"]["counts"], "replay": [(x["item"], x["per_item"][0]["outcome"] if x["per_item"] else x["harness_error"]) for x in out["replay"]],
                      "gpu_wall_s": out["gpu_wall_s"]}))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 5 and a[0] == "controls":
        controls(a[1], a[2], a[3], a[4])
    elif len(a) in (4, 5) and a[0] == "score":
        its = json.load(open(a[2]))["items"]
        if len(a) == 5:
            want = set(a[4].split(","))
            its = [i for i in its if i["id"] in want]
        r = score(a[1], its, a[3])
        print(json.dumps({k: v for k, v in r.items() if k != "per_item"}, indent=1, default=str))
    else:
        sys.exit(__doc__)
