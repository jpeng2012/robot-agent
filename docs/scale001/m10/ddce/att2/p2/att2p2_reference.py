"""ATT2-P2 I4: the offline reference (E2) of each diagnosed refused move (P2_PROTOCOL.md §7; frozen at 954852f).

Built after the deployed episode has returned (turn-147 clarification), from the decision snapshot S the stack saved:
  - oracle planner arms B1-B3, replan, rest of plan and the F060 chain: F060's `analyse` (unchanged, rollouts off)
    on the episode's F060 Tap points up to this refusal, with S restored first;
  - §7.2 reference execution: candidate selection in F060 order on the true poses (stop at the first clean run;
    selection = repeat 1), then repeats 2 and 3 of the selected candidate, each from a fresh full restore of S with
    the §5.4 checks, seeds ref_seed(r) = task_seed*1000 + 900 + r applied to numpy's global generator and to the
    scripted controller's `seed` attribute; F060's `execute_move` unchanged;
  - §7.3 stability, §7.4/§7.5 labels through att2_backfill.offline_reference / _label (frozen, unchanged), with the
    P2 overrides: unstable / unavailable when B2 refuses; H_exec when B2 accepts and the reference stably fails;
    majority and MAD-tau labels as sensitivities.
The reference is written only to `privileged`. Nothing here is passed to an arm (att2p2_arms.decide asserts it).
Pure functions (`stability`, `labels`) are CPU-tested; `build` needs the simulator."""
import math
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import att2_backfill as BF  # noqa: E402

CORE = ("H_boundary", "H_est", "H_bound", "reference_failed", "unstable", "unavailable")


def ref_seed(task_seed, r):
    return int(task_seed) * 1000 + 900 + int(r)


# ------------------------------------------------------------------ pure parts (CPU-tested)
def stability(runs):
    """§7.3 from the selected candidate's repeats [{clean, ok, error?, restore_ok}] (repeat 1 = the selection run)."""
    if not runs:
        return "unavailable", "no candidate on the true model"
    if any(not r.get("restore_ok", True) for r in runs):
        return "infrastructure", "restoration check failed before a repeat"
    if any(r.get("error") for r in runs):
        return "unavailable", "the selected candidate's execution raised an error"
    clean = [bool(r.get("clean")) for r in runs]
    if all(clean):
        return "executes", None
    if not any(clean):
        return "fails_under_reference", None
    return "unstable", None


def majority(runs):
    ok = [r for r in runs if not r.get("error")]
    if len(ok) < 2 or len(ok) != len(runs):
        return None
    return sum(bool(r.get("clean")) for r in ok) >= 2


def core_label(label):
    s = set(label)
    if {"H_bound", "H_boundary"} <= s:
        return "H_bound+H_boundary"
    return next((c for c in CORE if c in s), None)


def labels(p, names, status, runs, tau, tau_mad):
    """`p`: an F060-shaped refused-move point (analyse output). Returns the reference block (privileged)."""
    q = dict(p)
    q["reference"] = {"move": {"clean": status == "executes", "repeatable": True}} if status in ("executes", "fails_under_reference") else None
    out = BF.offline_reference("refused_move", q, tau, names)
    scene = "H_scene" in out["label"]
    truth_ok = out["truth_accepts"]

    def finish(label, exec_status):
        label = [x for x in label if x not in ("no reference", "H_scene")]
        if not truth_ok and exec_status in ("unstable", "unavailable", "infrastructure"):
            label = ["unstable" if exec_status == "unstable" else "unavailable"]
        if truth_ok and exec_status == "fails_under_reference":
            label = label + ["H_exec"]
        return label + (["H_scene"] if scene else [])
    exec_ok = {"executes": True, "fails_under_reference": False}.get(status)
    out["label"] = finish(out["label"], status)
    out["core"] = core_label(out["label"])
    out["status"] = status
    out.pop("label_nonrepeatable_unstable", None)
    out.pop("f060_repeatable", None)
    maj = majority(runs)
    mstat = status if status in ("executes", "fails_under_reference") else ({True: "executes", False: "fails_under_reference"}.get(maj, status))
    lab_m = finish(BF._label(truth_ok, maj if status not in ("executes", "fails_under_reference") else exec_ok, out["estimate_error_m"],
                             out.get("b2_clearance_shortfall_m"), tau, scene), mstat)
    lab_mad = finish(BF._label(truth_ok, exec_ok, out["estimate_error_m"], out.get("b2_clearance_shortfall_m"), tau_mad, scene), status)
    out["majority"] = {"status": mstat, "label": lab_m, "core": core_label(lab_m)}
    out["mad"] = {"tau_m": tau_mad, "status": status, "label": lab_mad, "core": core_label(lab_mad)}   # R147-F3: the scorer reads status
    return out


# ------------------------------------------------------------------ simulator part (Stage 0 / development, authorized runs only)
def _check(B, S, sim, t, at):
    """Full restore of S and the §5.4 checks against S's truth and contact set (`S.contacts`)."""
    try:
        ok, bad = S.restore()
    except Exception as e:                                              # a raising restore is a failed restore (R150 F2)
        ok, bad = False, [f"restore raised {e!r}"[:300]]
    now = B.truth(sim, t)
    worst = max([math.hypot(now[o][0] - at[o][0], now[o][1] - at[o][1]) for o in at] or [0.0])
    yaw = max([abs((now[o][3] - at[o][3] + math.pi) % (2 * math.pi) - math.pi) for o in at] or [0.0])
    good = bool(ok and not bad and worst <= 0.001 and yaw <= math.radians(1.0) and B.contacts(sim) == S.contacts)
    try:
        rh = S.digest_now()
    except Exception as e:
        rh = f"digest raised {e!r}"[:300]
    return good, {"hash_equal": bool(ok), "max_pose_m": worst, "max_yaw_rad": yaw, "restored_hash": rh}


def _seed(ctl, s):
    np.random.seed(s)
    set_on = []
    for k, c in enumerate(ctl):
        if hasattr(c, "seed"):
            c.seed = s
            set_on.append(k)
    return set_on


def execute_repeats(B, S, sim, t, i, tgt, cands, ctl, task_seed, at):
    """§7.2: selection (repeat 1) and repeats 2-3 of the selected candidate. Returns (runs, selection tries)."""
    tries, runs = [], []
    for c in cands:
        good, chk = _check(B, S, sim, t, at)
        s = ref_seed(task_seed, 1)
        seeded = _seed(ctl, s)
        x = B.F60.execute_move(sim, t, B.F60._state(sim), i, tgt, c["id"], ctl)
        x.update({"seed": s, "seeded_controllers": seeded, "restore_ok": good, "restore": chk, "repeat": 1})
        tries.append(x)
        if not good or x.get("clean"):
            break
    if not tries:
        return [], []
    runs.append(tries[-1])
    for r in (2, 3):
        good, chk = _check(B, S, sim, t, at)
        s = ref_seed(task_seed, r)
        seeded = _seed(ctl, s)
        x = B.F60.execute_move(sim, t, B.F60._state(sim), i, tgt, tries[-1]["candidate"], ctl)
        x.update({"seed": s, "seeded_controllers": seeded, "restore_ok": good, "restore": chk, "repeat": r})
        runs.append(x)
    return runs, tries


def build(B, stack, tap, rec, ctl, task, defs):
    """References for every diagnosed refused move of one finished episode (the stack is uninstalled)."""
    sim, m = stack.m.sim, stack.m
    tau, tau_mad = float(defs["tau_m"][stack.level]), float(defs["tau_mad_m"][stack.level])
    tap_ref = [k for k, p in enumerate(tap.points) if p["kind"] == "refusal"]
    ours = [(tr, S) for tr, S in zip(stack.traces, stack.snapshots) if tr["kind"] == "refused_move"]
    for n, (tr, S) in enumerate(ours):
        S.contacts = tr["privileged"]["contacts_at_S"]
        e0 = (tr.get("runtime") or {}).get("e0")
        if e0 is None or n >= len(tap_ref):
            tr["privileged"]["reference"] = {"status": "unavailable", "why": "no matching F060 tap point", "label": ["unavailable"], "core": "unavailable"}
            continue
        k = tap_ref[n]
        p = tap.points[k]
        if (int(p["object"]), [list(map(float, s)) for s in p["st"]]) != (int(e0["object"]), e0["st"]):
            tr["privileged"]["reference"] = {"status": "unavailable", "why": "F060 tap point does not match the diagnosed refusal", "label": ["unavailable"], "core": "unavailable"}
            continue
        at = tr["privileged"]["truth_at_S"]
        good, chk = _check(B, S, sim, task, at)
        if not good:
            tr["privileged"]["reference"] = {"status": "infrastructure", "why": "restore of S failed before the oracle arms", "restore": chk, "label": ["unavailable"], "core": "unavailable"}
            continue
        d = B.F60.analyse(sim, task, types.SimpleNamespace(m=m, points=tap.points[:k + 1]), rec, ctl, rollouts=False)[-1]
        good, chk = _check(B, S, sim, task, at)
        hm = B.F60._true_model(sim, task)
        cands = list(hm.cands[int(e0["object"])])
        runs, tries = execute_repeats(B, S, sim, task, int(e0["object"]), tuple(e0["target"]), cands, ctl, task["seed"], at) if good else ([], [])
        status, why = stability(runs) if good else ("infrastructure", "restore of S failed before the reference")
        ref = labels(d, list(m.objs), status, runs, tau, tau_mad)
        ref.update({"why": why, "selection": [{k2: x.get(k2) for k2 in ("candidate", "clean", "ok", "error", "seed", "restore_ok")} for x in tries],
                    "repeats": [{k2: x.get(k2) for k2 in ("repeat", "candidate", "clean", "ok", "error", "seed", "seeded_controllers", "restore_ok", "restore", "steps", "others_moved_m")} for x in runs],
                    "oracle": {a: d.get(a) for a in ("B1", "B2", "B3")}, "replan_oracle": d.get("replan"), "chain": d.get("chain"),
                    "rest_of_plan": d.get("rest_of_plan"), "f060_point": k, "seed_note": "F060's scripted experts are deterministic: if no component consumes the seed, the repeats test restore and execution determinism"})
        tr["privileged"]["reference"] = ref
    return [tr for tr, _ in ours]
