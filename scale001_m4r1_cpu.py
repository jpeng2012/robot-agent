#!/usr/bin/env python3
"""SCALE001-M4-R1 CPU analysis of stack_blocks_three rollouts (no simulator, no GPU, no model call).

  policy-venv/bin/python scale001_m4r1_cpu.py existing <out.json>              existing development traces (M1-B2a/B2b,
                                                                              seeds 3110-3119): trigger design input
  policy-venv/bin/python scale001_m4r1_cpu.py headroom <run_dir,...> <out.json>  readiness baseline (frozen manifest):
                                                                              actionable-failure intersection + CIs

Everything privileged here (object poses, relation geometry, final states) is EVALUATION-ONLY OFFLINE DIAGNOSIS read from
the server's privileged record; none of it is, or becomes, a runtime input. Runtime-observable quantities are marked as
such: the commanded gripper (release events), the step counter, and the head-camera frames the policy received.

Definitions (frozen in docs/scale001/m4r1/baseline_manifest.json before the readiness rollouts):
  release k          the k-th commanded gripper opening of either arm (summary grip_events "to": "open")
  trigger(k)         step release_k + W (W = settle window); a runtime-observable event (no privileged input)
  stacked            b2_on_b1 of the frozen labeller (RoboTwin's own check_success geometry, gripper terms removed)
  disruption         b2_on_b1 held at rest (labeller relation run >= SUSTAIN) and is later lost and not re-held at the
                     end (previous subgoal destroyed); the loss step and the release that preceded it are recorded
  misplacement       a failure in which b2_on_b1 never held (the first stacking never succeeded); reported separately
  final block state  on_table: |z - 0.765| < 0.005 and at rest; flat: a cube axis within 10 deg of world z;
                     in_reach: inside the labeller REACH_BOX; off_table: z < 0.70
  physically_recoverable (inference from the final state, simulator truth): every block on the table (or still stacked
                     correctly), flat, in reach -> "recoverable"; any block off the table -> "irreversible"; else "unknown"
  budget             steps remaining after the first trigger at or after the loss: 1200 - trigger_step; sufficient if
                     >= R_MIN (the restoration budget, frozen in the manifest)
  observable         the frozen M4-R0 colour rule (docs/scale001/m4r0, a conventional generic reference, NOT a provider)
                     says "block2 not on block1" in two consecutive decided head frames at or after the loss and no later
                     than the trigger step + 100 (the frames the recorder saved; frames are sparse)"""
import ast
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_m1b2_labels as LB  # noqa: E402
import scale001_m4r0_cpu as C0  # noqa: E402

OUT = "/home/user/workspace/robot_policy/external/scale001/out"
W, EP_STEPS, R_MIN, OBS_WINDOW = 50, 1200, 300, 100


def _pj(x):
    return x if isinstance(x, dict) else ast.literal_eval(x)


def _priv(ep):
    seed, epn = int(ep.rsplit("seed", 1)[1]), os.path.basename(ep).split("_")[0]
    pd = f"{os.path.dirname(os.path.dirname(ep))}/privileged"
    p = glob.glob(f"{pd}/priv_stack_blocks_three_seed{seed}_{epn}.jsonl") or glob.glob(f"{pd}/priv_stack_blocks_three_seed{seed}.jsonl")
    return p[0] if p else None


def _flat(q):
    Rm = C0._quat_R(q)
    return bool(max(abs(Rm[2, i]) for i in range(3)) > math.cos(math.radians(10)))


def _final_states(priv_rows, hdr):
    ent = _pj(hdr["task_attribute_entities"])
    last = [r for r in priv_rows if r.get("objects")][-1]
    obj = _pj(last["objects"])
    (x0, x1), (y0, y1) = LB.REACH_BOX
    out = {}
    for b in ("block1", "block2", "block3"):
        p = obj[ent[b]]
        out[b] = {"pos": [round(float(v), 4) for v in p[:3]], "on_table": abs(p[2] - 0.765) < 0.005, "off_table": p[2] < LB.OFF_TABLE_Z, "flat": _flat(p[3:7]),
                  "in_reach": x0 <= p[0] <= x1 and y0 <= p[1] <= y1, "z": round(float(p[2]), 4)}
    return out


def _stacked_at(priv_rows, hdr, steps):
    by = {int(r["step"]): r for r in priv_rows if "step" in r and r.get("objects")}
    vals = [LB.relations("stack_blocks_three", by[s], hdr).get("b2_on_b1") if s in by else None for s in steps]
    return vals


def _observable(ep, priv_rows, hdr, loss, until):
    """Frozen M4-R0 colour rule on the saved head frames in [loss, until]: two consecutive decided 'not on' frames."""
    from PIL import Image
    cams = _pj(hdr["cameras"])
    Rc, Cc = C0._cam(cams["head_camera"]["pose_at_reset"])
    dec = []
    for f in sorted(glob.glob(f"{ep}/frames_native/s*_head_camera.jpg")):
        s = int(os.path.basename(f)[1:5])
        if s < loss or s > until:
            continue
        bl = C0._blobs(np.asarray(Image.open(f).convert("RGB")))
        ct, cb = bl.get("green"), bl.get("red")
        if ct is None or cb is None:
            continue
        dec.append((s, abs(ct["u"] - cb["u"]) < 0.6 * cb["w"] and 0 < cb["v"] - ct["v"] < 1.6 * cb["h"]))
    det = next((dec[i + 1][0] for i in range(len(dec) - 1) if not dec[i][1] and not dec[i + 1][1]), None)
    return {"decided_frames": len(dec), "detected_at_step": det}


def episode_facts(ep):
    summ = json.load(open(f"{ep}/summary.json"))
    pp = _priv(ep)
    if pp is None:
        return {"episode": os.path.relpath(ep, OUT), "error": "no privileged record"}
    lab = LB.label(pp, f"{ep}/steps.jsonl")
    rows = [json.loads(l) for l in open(pp)]
    hdr, recs = rows[0], rows[1:]
    rel = [g for g in summ.get("grip_events", []) if g["to"] == "open"]
    n = int(summ["steps"])
    trig = []
    for k, g in enumerate(rel, 1):
        t = g["step"] + W
        if t >= n:
            continue
        v = _stacked_at(recs, hdr, range(t - 4, t + 1))
        trig.append({"release_index": k, "release_step": g["step"], "arm": g["arm"], "trigger_step": t, "stacked_at_trigger": None if None in v else all(v),
                     "unstacked_at_trigger": None if None in v else not any(v)})
    runs = lab["relations"]["b2_on_b1"]["runs"]
    held = [r for r in runs if r[1] - r[0] + 1 >= LB.SUSTAIN]
    fin = _final_states(recs, hdr)
    stacked_end = bool(lab["relations"]["b2_on_b1"]["at_end"])
    out = {"episode": os.path.relpath(ep, OUT), "seed": int(summ["seed"]), "success": bool(summ["success_signal_seen"]), "steps": n, "closed_by": summ.get("closed_by"),
           "releases": [{"k": k, "step": g["step"], "arm": g["arm"]} for k, g in enumerate(rel, 1)], "b2_on_b1_runs": runs, "b3_on_b2_runs": lab["relations"]["b3_on_b2"]["runs"],
           "triggers": trig, "final": fin}
    if out["success"]:
        out["failure_class"] = None
        return out
    if held and not stacked_end:
        loss = held[-1][1] + 1
        prev = [r for r in rel if r["step"] <= loss]
        first_t = next((t for t in trig if t["trigger_step"] >= loss), None)
        out["failure_class"] = "disruption"
        out["disruption"] = {"held_from": held[-1][0], "lost_at_step": loss, "preceding_release_index": len(prev), "steps_after_preceding_release": loss - prev[-1]["step"] if prev else None,
                             "first_trigger_at_or_after_loss": first_t, "remaining_steps_at_that_trigger": None if first_t is None else n - first_t["trigger_step"] if n < EP_STEPS else EP_STEPS - first_t["trigger_step"],
                             "regrasp_after_loss": any(g["step"] > loss for g in summ.get("grip_events", []) if g["to"] == "closed")}
        until = (first_t["trigger_step"] if first_t else loss) + OBS_WINDOW
        out["disruption"]["observability"] = _observable(ep, recs, hdr, loss, until)
    elif not held:
        out["failure_class"] = "misplacement (b2_on_b1 never held)"
    else:
        out["failure_class"] = "stacked at end, b3_on_b2 not achieved"
    blocks = list(fin.values())
    out["physically_recoverable"] = ("irreversible" if any(b["off_table"] for b in blocks) else
                                     "recoverable" if all((b["on_table"] or abs(b["z"] - 0.815) < 0.006) and b["flat"] and b["in_reach"] for b in blocks) else "unknown")
    return out


def existing(out):
    eps = sorted(glob.glob(f"{OUT}/m1b2/b2_stack_blocks_three_*/record/ep*_seed*") + glob.glob(f"{OUT}/m1b2b/b2b_stack_blocks_three/record/ep*_seed*"))
    rows = [episode_facts(e) for e in eps]
    res = {"source": "existing development traces (M1-B2a / M1-B2b), evaluation-only offline diagnosis", "constants": {"W": W, "R_MIN": R_MIN, "OBS_WINDOW": OBS_WINDOW},
           "summary": summarize(rows), "episodes": rows}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res["summary"], indent=1))


def _cp(k, n, a=0.05):
    """Clopper-Pearson interval (beta quantiles by bisection on the regularized incomplete beta via scipy if present)."""
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return [round(lo, 3), round(hi, 3)]


def summarize(rows):
    rows = [r for r in rows if "error" not in r]
    fails = [r for r in rows if not r["success"]]
    dis = [r for r in fails if r["failure_class"] == "disruption"]
    trig_fire = [t for r in rows for t in r["triggers"] if t["release_index"] >= 2]
    s = {"episodes": len(rows), "scenes": len({r["seed"] for r in rows}), "successes": len(rows) - len(fails), "failures": len(fails),
         "failure_rate": round(len(fails) / len(rows), 3) if rows else None, "failure_rate_ci95_episode_level": _cp(len(fails), len(rows)) if rows else None,
         "failure_classes": {c: sum(r["failure_class"] == c for r in fails) for c in sorted({r["failure_class"] for r in fails})},
         "disruptions": len(dis),
         "disruption_preceding_release_index": sorted(r["disruption"]["preceding_release_index"] for r in dis),
         "disruption_steps_after_release": sorted(r["disruption"]["steps_after_preceding_release"] for r in dis if r["disruption"]["steps_after_preceding_release"] is not None),
         "disruption_with_trigger_after_loss": sum(r["disruption"]["first_trigger_at_or_after_loss"] is not None for r in dis),
         "disruption_unstacked_at_that_trigger": sum(bool((r["disruption"]["first_trigger_at_or_after_loss"] or {}).get("unstacked_at_trigger")) for r in dis),
         "disruption_budget_sufficient": sum((r["disruption"]["remaining_steps_at_that_trigger"] or 0) >= R_MIN for r in dis),
         "disruption_observable": sum(r["disruption"]["observability"]["detected_at_step"] is not None for r in dis),
         "disruption_physically_recoverable": sum(r["physically_recoverable"] == "recoverable" for r in dis),
         "disruption_regrasp_by_pi05_after_loss": sum(r["disruption"]["regrasp_after_loss"] for r in dis),
         "releases_per_episode": {"success": sorted(len(r["releases"]) for r in rows if r["success"]), "failure": sorted(len(r["releases"]) for r in fails)},
         "triggers_k_ge_2": {"n": len(trig_fire), "stacked": sum(bool(t["stacked_at_trigger"]) for t in trig_fire), "unstacked": sum(bool(t["unstacked_at_trigger"]) for t in trig_fire)}}
    it = [r for r in rows if any(t["release_index"] == 2 and t.get("stacked_at_trigger") and EP_STEPS - t["trigger_step"] >= R_MIN for t in r["triggers"])]
    s["bridge_success_given_intact_at_release2_trigger"] = {"n": len(it), "successes": sum(r["success"] for r in it), "rate": round(sum(r["success"] for r in it) / len(it), 3) if it else None,
                                                             "ci95": _cp(sum(r["success"] for r in it), len(it)) if it else None,
                                                             "note": "pi0.5 completion rate from a standing 2-block stack at the release-2 trigger with >= R_MIN steps left (episodes later disrupted count as failures): a proxy for completion after a restoration, not a measurement of it"}
    act = [r for r in dis if (r["disruption"]["first_trigger_at_or_after_loss"] or {}).get("unstacked_at_trigger") and (r["disruption"]["remaining_steps_at_that_trigger"] or 0) >= R_MIN
           and r["disruption"]["observability"]["detected_at_step"] is not None and r["physically_recoverable"] == "recoverable"]
    s["actionable_intersection"] = len(act)
    s["actionable_episodes"] = [r["episode"] for r in act]
    s["actionable_rate"] = round(len(act) / len(rows), 3) if rows else None
    s["actionable_rate_ci95_episode_level"] = _cp(len(act), len(rows)) if rows else None
    return s


def headroom(dirs, out):
    eps = sorted(e for d in dirs for e in glob.glob(f"{d}/record/ep*_seed*"))
    rows = [episode_facts(e) for e in eps]
    res = {"source": "M4-R1 readiness baseline (arm A, frozen manifest), evaluation-only offline diagnosis", "constants": {"W": W, "R_MIN": R_MIN, "OBS_WINDOW": OBS_WINDOW},
           "summary": summarize(rows), "episodes": rows}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res["summary"], indent=1))


def power(out, a_rates, r_rates, q, loss_rate, ns, gate_net=3, gate_loss=1, sims=20000):
    """Monte-Carlo probability that a paired C-vs-B comparison on n pairs meets 'gains - losses >= gate_net and losses <=
    gate_loss'. Per pair: gain with prob a*r*q (actionable, restored, then completed by pi0.5); loss with prob loss_rate
    (the capability acted and broke an episode B completes). Pairs treated as independent (an optimistic simplification
    when two policy seeds share a scene; reported as such). Planning aid only."""
    rng = np.random.default_rng(0)
    rows = []
    for n in ns:
        for a in a_rates:
            for r in r_rates:
                g = rng.binomial(n, a * r * q, sims)
                lo = rng.binomial(n, loss_rate, sims)
                rows.append({"pairs": n, "actionable_rate": a, "restore_rate": r, "completion_after_restore": q, "loss_rate": loss_rate,
                             "expected_gains": round(n * a * r * q, 2), "p_gate": round(float(np.mean((g - lo >= gate_net) & (lo <= gate_loss))), 3)})
    json.dump({"gate": {"net": gate_net, "max_losses": gate_loss}, "rows": rows, "note": power.__doc__}, open(out, "w"), indent=1)
    return rows


if __name__ == "__main__":
    if sys.argv[1:2] == ["existing"] and len(sys.argv) == 3:
        existing(sys.argv[2])
    elif sys.argv[1:2] == ["headroom"] and len(sys.argv) == 4:
        headroom(sys.argv[2].split(","), sys.argv[3])
    else:
        sys.exit(__doc__)
