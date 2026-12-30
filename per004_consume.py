#!/usr/bin/env python3
"""PER004: which shown features a program actually READ, and whether an incorrect one changed its actions. Post hoc.

  <project python> per004_consume.py <eval_dir> main=<main repository root> out=<out.json> [profile=all|<layout,...>]

Non-interfering: nothing here runs during the evaluation and the programs are not changed. A finished episode's
recorded inputs (every observation as shown, every skill outcome) are fed again to the SAME program bytes in the SAME
sandbox, without a simulator. The programs are deterministic, so the replay must reproduce the recorded actions; when
it does not, that episode is reported as `replay not exact` and no attribution is made for it.

  consumed at decision k    the replay with that feature's geometry REMOVED from observation k (the adapter's own
                            unavailable entry) fails at decision k: the program indexed the feature there. A read through
                            a membership test or .get() would not be detected; neither frozen program reads features so.
  influenced the action     the replay with that feature REPLACED by the reference truth in observation k (ring: true
                            centre; shank: declared axis moved to the visible one) returns a different action at k, or at
                            a later decision on the recorded later observations (open loop: the later observations are
                            those of the actual run, so only the first changed action is meaningful).
Incorrect = shown as valid and beyond per004_eval_score.WRONG; analysed at every such observation. A consumption
profile over every decision is computed for the layouts named in `profile` (default: every episode). Truth is read
here; this is diagnostics."""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import per004_adapter as AD  # noqa: E402
import per004_eval_score as SC  # noqa: E402
import per004_run as RN  # noqa: E402

GEOMETRY = ("center", "normal", "inner_r", "axis", "radius", "frame")
KEYS = ("skill", "objects", "params")


def inputs(steps):
    obs = [s["shown"] for s in steps]
    last = [None] + [{"status": s["status"], "steps": s["steps"], "action": s["action"], **({"result": s["result"]} if s.get("result") is not None else {})} for s in steps[1:]]
    recorded = [{k: s["action"].get(k) for k in KEYS} for s in steps[1:]]          # the action that led to observation k + 1
    return obs, last, recorded


def replay(VC, code, obs, last, alter=None):
    """Decisions of the program on the given inputs: a list of ("action", {...}), ("stop", reason) or ("error", text)."""
    obs = list(obs)
    if alter is not None:
        obs[alter[0]] = alter[1]
    sess, out = VC.Loaded(code), []
    try:
        err = sess.reset(obs[0])
        if err is not None:
            return [("error", str(err)[-200:])]
        for o, la in zip(obs, last):
            a, err = sess.act(o, la)
            if err is not None:
                out.append(("error", str(err)[-200:]))
                break
            if a.get("stop"):
                out.append(("stop", str(a.get("reason"))))
                break
            out.append(("action", {k: a.get(k) for k in KEYS}))
    finally:
        sess.close()
    return out


def without(o, ref):
    o = copy.deepcopy(o)
    o["features"][ref] = {k: v for k, v in o["features"][ref].items() if k not in GEOMETRY}
    return o


def with_truth(o, ref, true_feats):
    o, t = copy.deepcopy(o), true_feats[ref]
    g = {k: t[k] for k in GEOMETRY if k in t}
    if "axis" in g:
        g["axis"] = [[c + d for c, d in zip(p, AD.VISIBLE_MINUS_DECLARED_M)] for p in g["axis"]]
    o["features"][ref] = {**o["features"][ref], **g}
    return o


def consumed(VC, code, obs, last, k, ref, base):
    """True when removing the feature from observation k makes the program fail at decision k, where it did not before."""
    if k < len(base) and base[k][0] == "error":
        return None                                                       # the recorded run already failed there: not attributable
    r = replay(VC, code, obs, last, (k, without(obs[k], ref)))
    return len(r) == k + 1 and r[-1][0] == "error"


def analyse(VC, code, steps, profile):
    obs, last, recorded = inputs(steps)
    base = replay(VC, code, obs, last)
    exact = [b[1] for b in base[:len(recorded)] if b[0] == "action"] == recorded and len(base) >= len(recorded)
    out = {"observations": len(steps), "replay_exact": exact, "incorrect": []}
    if not exact:
        out["replay_mismatch_at"] = next((i for i, r in enumerate(recorded) if i >= len(base) or base[i] != ("action", r)), None)
    for k, s in enumerate(steps):
        for ref, kind in SC.incorrect(s).items():
            rec = {"k": k, "feature": ref, "kind": kind, "errors": s["errors"][ref], "basis": s["shown_features"][ref].get("basis"), "camera": (s["shown_features"][ref].get("source") or {}).get("camera")}
            if exact:
                rec["consumed"] = consumed(VC, code, obs, last, k, ref, base)
                alt = replay(VC, code, obs, last, (k, with_truth(obs[k], ref, s["true"]["features"])))
                first = next((i for i in range(k, max(len(base), len(alt))) if i >= len(base) or i >= len(alt) or base[i] != alt[i]), None)
                rec["action_changed_at_k"] = first == k
                rec["first_changed_decision"] = first
            else:
                rec["consumed"] = rec["action_changed_at_k"] = rec["first_changed_decision"] = None
            out["incorrect"].append(rec)
    if profile and exact:
        out["consumption_profile"] = {ref: [k for k in range(len(obs)) if set(GEOMETRY) & set(obs[k]["features"].get(ref, {})) and consumed(VC, code, obs, last, k, ref, base)] for ref in obs[0]["features"]}
    return out


def main(eval_dir, main, out, profile="all", VC=None):
    if VC is None:
        import vabar002_coder as VC
    prof, res = (None if profile == "all" else {int(x) for x in profile.split(",") if x}), {}
    for policy, rel in RN.POLICIES.items():
        code = (Path(main) / rel).read_text()
        for cond in AD.CONDITIONS:
            f = Path(eval_dir) / policy / cond / "steps.jsonl"
            if not f.exists():
                continue
            by = {}
            for line in f.read_text().splitlines():
                s = json.loads(line)
                by.setdefault(s["seed"], []).append(s)
            cell = {}
            for seed, steps in sorted(by.items()):
                want = prof is None or seed in prof
                if (want or any(SC.incorrect(s) for s in steps)) and steps[0]["cmd"] == "reset":
                    cell[str(seed)] = analyse(VC, code, steps, want)
            res[f"{policy}/{cond}"] = cell
            print(policy, cond, "episodes analysed", len(cell), "incorrect observations", sum(len(v["incorrect"]) for v in cell.values()), "not exact", sum(not v["replay_exact"] for v in cell.values()), file=sys.stderr, flush=True)
    Path(out).write_text(json.dumps({"method": __doc__.split("\n\n")[1], "profile_layouts": "all" if prof is None else sorted(prof), "cells": res}, indent=1) + "\n")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if "=" not in x]
    kw = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    if len(a) == 1 and "main" in kw and "out" in kw:
        main(a[0], **kw)
    else:
        sys.exit(__doc__)
