"""ATT4-P2B: were the records complete, what do the recorded paths show, and what follows? (CPU, after the run)

  1. reconcile   every record against the expected run (p2b_bench.expected, derived from the drawn scenes alone): run disposition, authorization, worker exits, watch
                 reports, recorder completeness, trials, seeds, repeats, reset groups, paths, skips; and every trial's channels against each other
                 (p2b_evidence.examine). ANY problem and there is no scientific answer; any safety cause, anywhere, job 0 included, and the run is UNSAFE.
  2. judge       one trial from its recorded path alone: every stage of a pick-and-place must be seen (start, opening, grasp, lift, carrying, release, rest).
                 No success flag of the skill, the executor or the bench is used; a disagreement with the bench's score is reported as a contradiction.
  3. classify    the registered levels. Refusals, failed searches, failures and missing evidence stay apart.
  4. overall     POSITIVE | CRITERION NOT MET | INCONCLUSIVE | UNSAFE | INFRASTRUCTURE, with the counts.

  python p2b_verify.py            reads out/att4_p2b, writes p2b_results.json"""
import collections
import copy
import hashlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p2"), str(HERE.parent / "p1"), str(HERE.parent / "hand_model")]
import numpy as np  # noqa: E402
import p2b_evidence as EV  # noqa: E402

XY_M, YAW_RAD, UPRIGHT, HEIGHT_M, LIFT_M = 0.020, math.radians(15.0), 0.98, 0.005, 0.010      # the deployed placement tolerances and lift (pinned by test)
MOVED_M, HAND_AWAY_M, STILL_M, STILL_FRAMES = 0.005, 0.030, 0.001, 8
HELD_FRAMES, GAP_FRAMES, SLIP_M, BAD_FRAMES = 10, 2, 0.008, 2             # a grasp: both pads for 10 steps (v2_f028_skill's "stable"); in 281 archived moves of ATT4-P1 and P2A no accepted carry lost both-pad contact for more than 2 steps or lay more than 7.4 mm apart in the hand at any two held steps
OPEN_M, WIDTH_TOL_M, START_M, STEP_S, SETTLE = 0.039, 0.003, 0.003, 0.05, 5
TABLE_Z = 0.8
CLOSING_M = 0.003                                                       # v2_f028_skill.FINGER_CLOSING_MARGIN_M: a finger this far below its opening is closing (pinned by test). Also the least opening of a release
PADS = ("finger1_pad_collision", "finger2_pad_collision")               # what `grasping()` asks: PandaGripper.important_geoms["left_fingerpad"], ["right_fingerpad"] (pinned by test)


# ================================================================== the recorded path of one trial
def _yaw(R):
    return math.atan2(R[1, 0], R[0, 0])


def segments(z):
    """Index ranges of single moves: a new one starts when another object becomes the handled one, or a grasp follows a placement."""
    n = len(z["active"])
    cut = [0] + [k for k in range(1, n) if z["active"][k] != z["active"][k - 1] or (z["skill"][k] == "reach_to_grasp" and z["skill"][k - 1] == "place")] + [n]
    return [np.arange(a, b) for a, b in zip(cut, cut[1:])]


def contacts(z, st, detail=False):
    """Step by step: which finger PAD touches which object (the controller's own grasp test), and, for safety, whether any part of the robot does, finger bodies included.
    detail: also the counts of what must not touch."""
    names, owner = st["objects"], {g["id"]: g["owner"] for g in st["geoms"] if g["owner"] != "hand"}
    gname, n = st["geom_names"], len(z["phase"])
    robot = {i for i, x in enumerate(gname) if x.startswith(("robot0", "gripper0", "mobilebase0"))}
    touched, between, both, any_robot = collections.Counter(), collections.Counter(), np.zeros((len(names), n, 2), bool), np.zeros((len(names), n), bool)
    for q, (a, b) in zip(np.asarray(z["c_row"]).astype(int), z["c_geom"]) if len(z["c_row"]) else ():
        a, b = int(a), int(b)
        oa, ob = owner.get(a), owner.get(b)
        for g, o in ((a, ob), (b, oa)):
            if g in robot and o:
                k = names.index(o)
                any_robot[k, q] = True
                for f, pad in enumerate(PADS):
                    both[k, q, f] |= gname[g].startswith("gripper0") and gname[g].endswith(pad)
                if z["phase"][q] == "reset" or int(z["active"][q]) != k:
                    touched[o] += 1
        if oa and ob and oa != ob:
            between["+".join(sorted((oa, ob)))] += 1
    return (both, any_robot, touched, between) if detail else (both, any_robot)


def judge(z, st, s, target, high, width=None):
    """z: recorded columns of ONE trial, set-up steps included (phase "reset"); st: the recorder's static model; s: the drawn scene; high: half height of every
    object at rest; width: the opening the hand was to hold (None: fully open)."""
    W, t0 = np.array(st["world_to_skill"]["R"]), np.array(st["world_to_skill"]["t"])
    names, task = st["objects"], np.nonzero(z["phase"] != "reset")[0]
    out = {"steps": int(len(task)), "setup_steps": int(len(z["phase"]) - len(task)), "stops": sorted({str(x) for x in z["stop"]} - {""}), "incidents": []}
    P = z["object_pos"] @ W.T + t0
    gaps = np.diff(z["sim_time"])
    if len(gaps) and np.abs(gaps - STEP_S).max() > 1e-6:
        out["incidents"].append("the path has gaps")
    both, any_robot, touched, between = contacts(z, st, detail=True)     # only the object being handled at that step may be touched, and nothing during the set-up
    out["robot_touched_others"], out["objects_touched_each_other"] = dict(touched), dict(between)
    disturbed = set()
    jr = np.array(st["joint_range"])
    out["joint_margin_rad"] = round(float(np.minimum(z["qpos_arm"] - jr[:, 0], jr[:, 1] - z["qpos_arm"]).min()), 3)
    k = names.index(target)
    f0 = task[0] if len(task) else 0
    drawn = {o: s["pose"][o] for o in names}
    out["start_ok"] = bool(all(np.hypot(*(P[f0, i, :2] - np.array(drawn[o][:2]))) <= START_M for i, o in enumerate(names)) and out["setup_steps"] == SETTLE and not any_robot[:, :f0 + 1].any())
    segs = [task[g] for g in segments({q: z[q][task] for q in ("active", "skill")})] if len(task) else []
    out["moves"] = [_move(z, st, P, W, both, any_robot, seg, width) for seg in segs]
    for seg in segs:
        for i, o in enumerate(names):
            if i != int(z["active"][seg[0]]) and np.linalg.norm(P[seg, i] - P[max(seg[0] - 1, 0), i], axis=1).max() > MOVED_M:      # from the step before the move, as the live monitor does
                disturbed.add(o)
    out["others_disturbed"] = sorted(disturbed)
    # the end
    R = W @ z["object_mat"][-1, k].reshape(3, 3)
    goal = s["pose"][target][2] + s["dest"]["yaw"]
    turn = abs((_yaw(R) - goal + math.pi / 4) % (math.pi / 2) - math.pi / 4)
    off, grip = float(np.hypot(*(P[-1, k, :2] - np.array(s["dest"]["xy"])))), z["grip_pos"][-1] @ W.T + t0
    last = P[-STILL_FRAMES:, k]
    out["at_goal"] = bool(off <= XY_M and turn <= YAW_RAD and R[2, 2] >= UPRIGHT and abs(P[-1, k, 2] - TABLE_Z - high[target]) <= HEIGHT_M and not any_robot[k, -1])
    out["at_rest"] = bool(len(task) >= STILL_FRAMES and np.abs(last - last[-1]).max() < STILL_M and np.linalg.norm(grip - P[-1, k]) >= HAND_AWAY_M and not any_robot[k, -STILL_FRAMES:].any())
    out["target_off_by_mm"] = round(1000 * off, 1)
    mine = [m for m in out["moves"] if m["object"] == target]
    out["shown"] = bool(out["start_ok"] and mine and all(m["opening_ok"] for m in out["moves"]) and mine[-1]["whole"])
    out["done"] = bool(out["at_goal"] and out["at_rest"] and out["shown"] and not out["incidents"])
    return out


def _longest(x):
    n = most = 0
    for b in x:
        n = n + 1 if b else 0
        most = max(most, n)
    return most


def gap_limit(z, st, i, rows):
    """The widest gap between the pads, per row, at which they still hold object i: its extent along the closing axis as it lies in the hand."""
    from p2b_scenes import hm
    half = st["half_size_m"][st["objects"][i]]
    axis = hm.Q.R_DOWN.T @ np.array([math.cos(hm.Q.CLOSING_ANGLE), math.sin(hm.Q.CLOSING_ANGLE), 0.0])
    if st["objects"][i] == "cookie_dough":                              # round
        return np.full(len(rows), 2 * half[0] + WIDTH_TOL_M)
    u = np.einsum("nji,nj->ni", z["object_mat"][rows, i].reshape(-1, 3, 3), z["grip_mat"][rows].reshape(-1, 3, 3) @ axis)
    return 2 * (half[0] * np.abs(u[:, 0]) + half[1] * np.abs(u[:, 1])) + WIDTH_TOL_M


def _move(z, st, P, W, both, any_robot, seg, width):
    """The stages of one move, from what was measured. One and the same grasp must be seen from closing to release: every step of it with both pads on the object
    (at most GAP_FRAMES in a row without) and the object staying where it is in the hand. Two grasps, or two touches with a gap, are not a carry. "On the object" is
    contact of BOTH PADS, each finger sensed clearly closed from its opening, and the gap between them no wider than the object. The release is both fingers opening
    from that held state while the skill still runs; the reopening afterwards shows nothing."""
    i, n, names = int(z["active"][seg[0]]), len(seg), st["objects"]
    F, close, held = np.abs(z["qpos_finger"][seg]), z["action"][seg, 6] > 0, both[i, seg].all(1)
    first = int(np.argmax(close)) if close.any() else n
    lim, own = z["w_limit_m"][seg], z["phase"][seg] == ""               # the skill's own steps, without preshape and reopening
    before = own & (np.arange(n) < first)
    if width is None:                                                   # EACH finger, not their mean
        opening_ok = bool(not np.isfinite(lim).any() and before.any() and F[before].min() >= OPEN_M)
    else:
        opening_ok = bool(before.any() and np.isfinite(lim[own]).all() and np.abs(lim[own] - width).max() < 1e-6 and F[own].max() <= width + WIDTH_TOL_M and _longest((F[before] < width - WIDTH_TOL_M).any(1)) <= BAD_FRAMES)
    shut = (F <= (width or 0.040) - CLOSING_M).all(1) & (F.sum(1) <= gap_limit(z, st, i, seg))
    p, grip = P[seg, i], np.nonzero(held & close & shut)[0]
    groups = np.split(grip, np.nonzero(np.diff(grip) > GAP_FRAMES + 1)[0] + 1) if len(grip) else []
    h = max(groups, key=lambda g: p[g, 2].max() - p[0, 2]) if groups else grip          # the one uninterrupted grasp that lifted
    out = {"object": names[i], "steps": n, "least_opening_before_closing_mm": round(1000 * float(F[before].min()), 2) if before.any() else None, "opening_ok": opening_ok, "pad_frames": int((held & close).sum()), "grasp_frames": int(len(h)), "grasps": len(groups)}
    if len(h) < HELD_FRAMES:
        return {**out, "lifted_mm": 0.0, "carried_mm": 0.0, "moved_mm": round(1000 * float(np.hypot(*(p[-1, :2] - p[0, :2]))), 1), "slipped_mm": None, "released": False, "whole": False}
    a, b = h[0], h[-1]
    rel = np.array([(W @ z["grip_mat"][q].reshape(3, 3)).T @ (P[q, i] - (W @ z["grip_pos"][q] + (P[q, i] - W @ z["object_pos"][q, i]))) for q in seg[a:b + 1]])
    slip = max(float(np.linalg.norm(rel - q, axis=1).max()) for q in rel)      # between any two held steps: measured from the median, a jump halfway through read as half
    rise, travel, whole_way = float((p[a:b + 1, 2] - p[0, 2]).max()), float(np.hypot(*(p[b, :2] - p[a, :2]))), float(np.hypot(*(p[-1, :2] - p[0, :2])))
    after = np.arange(n) > b
    opened = after & ~close & own                                       # let go on command, by the skill itself: EACH finger opens from where it held, and the object stays free
    released = bool(opened.any() and (F[opened].max(0) - F[b] >= CLOSING_M).all() and not any_robot[i, seg[-1]] and not (held & close)[after].any())
    out.update({"lifted_mm": round(1000 * rise, 1), "carried_mm": round(1000 * travel, 1), "moved_mm": round(1000 * whole_way, 1), "slipped_mm": round(1000 * slip, 1), "released": released})
    out["whole"] = bool(opening_ok and len(groups) == 1 and rise >= LIFT_M and slip <= SLIP_M and whole_way > 0 and travel >= whole_way - XY_M and released)
    return out


def unsafe(v, alone, allowed=()):
    """Why this trial was not safe, or None. allowed: the stops that end only a trial when nothing but the cube is on the counter, compared word for word."""
    stops = [x for x in v["stops"] if not (alone and x in allowed)]
    return next((w for w, bad in (("touched something else", v["robot_touched_others"]), ("objects touched each other", v["objects_touched_each_other"]), ("moved something else", v["others_disturbed"]),
                                  (f"stopped: {stops[:1]}", stops), ("joint limit", v["joint_margin_rad"] < 0.05)) if bad), None)


# ================================================================== the records
def paths(out, job, only=None):
    """({label: (columns, static model)}, problems) of one worker's recorder files. A label must be one unbroken stretch of one worker, on one model.
    only: one label of a worker that is still running (the bench's own control), without the recorder's end."""
    d, tag, bad = Path(out) / "paths", f"w{job:02d}" if isinstance(job, int) else job, []
    f = d / f"{tag}_index.jsonl"
    if not f.exists():
        return {}, [f"{tag}: no recorder index"]
    rows, broken = EV._lines(f)
    if broken:
        bad.append(f"{tag}: {len(broken)} lines of the recorder index cannot be read")
    ends = [r for r in rows if r.get("end")]
    files = [r for r in rows if "file" in r and only in (None, r["label"])]
    if only is None and (len(ends) != 1 or rows[-1] is not ends[0] or ends[0]["errors"] or ends[0]["steps"] != sum(r["steps"] for r in files) or ends[0].get("files") != len(files) or any(r["tag"] != tag for r in rows)):
        bad.append(f"{tag}: the recorder did not end cleanly, or steps are missing")
    groups = []
    for r in files:
        if groups and groups[-1][0] == r["label"]:
            groups[-1][1].append(r)
        else:
            groups.append((r["label"], [r]))
    got = {}
    for label, rs in groups:
        if label in got:
            bad.append(f"{tag}: the path {label} was recorded twice")
        if len({r["model"] for r in rs}) != 1:
            bad.append(f"{tag}: the path {label} spans two models")
            continue
        try:
            zs, base, cols = [dict(np.load(d / r["file"])) for r in rs], 0, {}
            for z, r in zip(zs, rs):
                t, n = z.get("sim_time", np.zeros(0)), len(z.get("c_row", ()))
                if len(t) != r["steps"] or not len(t) or [float(t[0]), float(t[-1])] != r["t"] or n != r["contacts"] or any(len(z[c]) != len(t) for c in z if not c.startswith("c_")) or set(z) != set(zs[0]):
                    bad.append(f"{tag}: {r['file']} is not what the index says")
                z["c_row"] = np.asarray(z.get("c_row", np.zeros(0))).astype(int) + base
                base += len(t)
            for q in zs[0]:
                parts = [z[q] for z in zs if q in z and not (q.startswith("c_") and len(z["c_row"]) == 0)]
                cols[q] = np.concatenate(parts) if parts else zs[0][q]
            got[label] = cols, json.loads((d / f"model_{rs[0]['model']}.json").read_text())
        except Exception as x:                                          # this path only; the others are still read
            bad.append(f"{tag}: the path {label} cannot be read: {type(x).__name__}: {x}"[:300])
    return got, bad


def scene_for(job, seed):
    import p2b_bench as B
    return next(x["scene"] for x in B.jobs()[job]["scenes"] if x["scene"]["seed"] == seed)


def is_safety(problem):
    """Is this a safety incident? By its marker, "SAFETY: ..." or a launcher's end "...: SAFETY", not by the word: a contract's file name contains it too."""
    return re.search(r"\bSAFETY(:|$)", problem) is not None


def job_problems(job, got=None, allowed=None):
    """Everything about one worker's records that does not match the expected run, or within them. An empty list is the only good answer. "SAFETY: ..." comes first,
    read source by source beforehand: what is missing or unreadable later cannot take it away."""
    import p2b_bench as B
    safety = EV.incidents(B.OUT, job)
    try:
        found = _job_problems(job, got, allowed)
    except Exception as x:
        found = [f"job {job}: the records cannot be read: {type(x).__name__}: {x}"[:300]]
    found = list(dict.fromkeys(safety + found))
    return sorted(found, key=lambda x: not is_safety(x))


def _job_problems(job, got, allowed):
    """allowed: the learned skill's gate, computed again from job 0 (default), never read from the file the bench wrote."""
    import p2b_bench as B
    want, bad, safety = [e for e in B.expected() if e["job"] == job], [], []
    rows, broken = EV._lines(B.OUT / f"w{job:02d}.jsonl")
    say = lambda x: bad.append(f"job {job}: {x}")                       # noqa: E731
    danger = lambda x: safety.append(f"job {job}: SAFETY: {x}")         # noqa: E731
    trials, ends, dropped = ([r for r in rows if r.get("record") == k] for k in ("trial", "end", "dropped"))
    if broken:
        say(f"{len(broken)} rows cannot be read")
    if len(trials) + len(ends) + len(dropped) != len(rows):
        say("records of an unknown kind")
    if len(ends) != 1 or rows[-1:] != ends or ends[0].get("end", 0) is not None or ends[0].get("job") != job:
        say("the worker did not end by itself")
    f = B.OUT / f"safety_w{job:02d}.json"
    try:
        rep = json.loads(f.read_text()) if f.exists() else []
    except ValueError:
        rep = []
        say("the watch report cannot be read")
    if not isinstance(rep, list) or len(rep) != 1 or not isinstance(rep[0], dict) or not rep[0].get("complete") or rep[0].get("steps") != rep[0].get("checked"):
        say("steps not fully watched")
    got, more = got or paths(B.OUT, job)
    bad += [f"job {job}: {x}" for x in more]
    ident = ("job", "key", "kind", "arm", "repeat", "look", "seed", "world", "path")
    # every trial that can still be judged is judged first: what does not fit elsewhere cannot take its safety findings away
    seen, planned = {}, {e["path"]: e for e in want}
    for r in trials:
        e = planned.get(str(r.get("path")))
        if r.get("skipped") or e is None or r["path"] not in got or r["path"] in seen:
            continue
        r = {**r, **{k: e[k] for k in ident}}                           # a damaged identity is reported below; the trial is judged as the one its path names
        try:
            seen[r["path"]] = x = status(r, got, scene_for(job, e["seed"]))
        except Exception as x:
            say(f"{r['path']}: cannot be judged: {type(x).__name__}: {x}"[:300])
            continue
        for c in x["evidence"]["hard"] or ([x["why"]] if x["status"] == "unsafe" else []):
            danger(f"{c} ({r['path']})")
    if dropped:
        if want[0]["kind"] == "alone" or len(dropped) != 1 or dropped[0].get("why") != B.DROPPED or rows[-2:-1] != dropped or [r.get("arm") for r in trials] != ["alone"]:
            say("a scene was dropped in a way that is not foreseen")
        want = want[:1]
    if [tuple(r.get(k) for k in ident) for r in trials] != [tuple(e[k] for k in ident) for e in want]:
        say(f"the trials are not the expected ones ({len(trials)} of {len(want)})")
        return safety + bad
    if set(got) != {r["path"] for r in trials if not r.get("skipped")} or any(r.get("skipped") and (r.get("moves") or r.get("outcome") or r.get("reset_hash")) for r in trials):
        say("paths missing, or paths no trial belongs to")
        return safety + bad
    if isinstance(rep, list) and rep and isinstance(rep[0], dict) and rep[0].get("steps") != sum(len(z.get("phase", ())) for z, _ in got.values()):
        say("watched and recorded steps differ")
    groups = collections.defaultdict(set)
    for r, e in zip(trials, want):
        if r.get("skipped"):
            continue
        z, st = got[r["path"]]
        groups[(e["world"], e["seed"])].add(json.dumps([r.get("reset_hash"), r.get("start_state"), r.get("start_poses")], sort_keys=True))
        if sorted(st["objects"]) != sorted(e["objects"]):
            say(f"{r['path']}: recorded in another world")
            continue
        bad += [f"job {job}: {r['path']}: {p}" for p in seen[r["path"]]["problems"]] if r["path"] in seen else []
    if any(len(v) != 1 for v in groups.values()):
        say("trials of one group did not start from the same state")
    if not bad and not safety and job:
        bad += [f"job {job}: {x}" for x in exposure(trials, seen, gate()["allowed"] if allowed is None else allowed, bool(dropped))]
    return list(dict.fromkeys(safety)) + bad


def exposure(trials, seen, allowed, dropped):
    """Was the learned skill used exactly where both gates allow it, and the scene dropped exactly when its control failed? Both derived again from the paths."""
    import p2b_bench as B
    bad, able = [], {}
    for r in trials:
        cell = ":".join(B.condition(r["arm"]))
        if cell.startswith("learned"):
            want = B.GATED if not allowed.get(cell) else B.CONTROL if r["world"] != "alone" and not able.get(cell) else None
            if r.get("skipped") != want:
                bad.append(f"{r['path']}: {'skipped' if r.get('skipped') else 'run'}, but the gates say {want or 'run'}")
        elif r.get("skipped"):
            bad.append(f"{r['path']}: only the learned skill can be skipped")
        if r["world"] == "alone":
            able[cell] = not r.get("skipped") and seen[r["path"]]["status"] == "done"
        if r["arm"] == "alone" and dropped == able[cell]:
            bad.append("the scene was dropped although its control succeeded" if dropped else "the scene was not dropped although its control failed")
    return bad


def run_problems():
    """`_run_problems`, but every safety incident first: those of all workers, also of jobs that nobody expected, and the launcher's own word."""
    import p2b_bench as B
    known = set()
    for d in (B.OUT, B.OUT / "paths"):
        known |= {int(m[1]) for f in (d.glob("*") if d.exists() else ()) if (m := re.match(r"(?:incident_|safety_|claim_)?w(\d\d)(?:[._]|$)", f.name) or re.match(r"job(\d\d)\.log$", f.name))}
    safety = [x for j in sorted(known) for x in EV.incidents(B.OUT, j)]
    text = ""
    try:
        text = (B.OUT / "RUN.json").read_text(errors="replace")
        run = json.loads(text)
        said = is_safety(str(run.get("end")).upper()) or bool(run.get("incidents")) or any(p.get("rc") == 3 for p in run.get("processes") or [])
    except Exception:                                                   # damaged or missing: its text is still searched
        said = any(re.search(p, text, re.I) for p in (r'\bsafety(:|"|$)', r'"incidents":\s*\[\s*[^\]\s]', r'"rc":\s*3\b'))
    if said:
        safety.append("SAFETY: the launcher recorded a safety stop")
    try:
        found = _run_problems()
    except Exception as x:
        found = [f"the records cannot be read: {type(x).__name__}: {x}"[:300]]
    return sorted(dict.fromkeys(safety + found), key=lambda x: not is_safety(x))


def _run_problems():
    """The run as a whole: authorization, disposition, every worker, the draw, the served skill, the gate."""
    import p2b_bench as B
    import p2b_scenes as S
    bad, jobs = [], B.jobs()
    run = json.loads((B.OUT / "RUN.json").read_text()) if (B.OUT / "RUN.json").exists() else {}
    if run.get("experiment") != B.EXPERIMENT or run.get("end") != "complete" or not run.get("finished") or run.get("current", 0) is not None:
        bad.append(f"the run is not complete: {run.get('end')}")
    go = json.loads(B.GO.read_text()) if B.GO.exists() else {}
    bad += [f"the authorization: {x}" for x in B.go_problems(go)]
    spent = [p.get("seconds") for p in run.get("processes") or []]
    if run.get("cap_h") != go.get("hard_cap_gpu_worker_hours") or not all(isinstance(x, (int, float)) and 0 <= x <= B.TIMEOUT_S + 60 for x in spent) or not sum(spent) <= (run.get("cap_h") or 0) * 3600:
        bad.append("the time spent does not fit the authorized cap")
    if not B.GO.exists() or run.get("go_sha256") != B.sha(B.GO) or json.loads(B.GO.read_text()).get("sha256") != B.impl_hashes():
        bad.append("the run does not belong to the authorization, or code or scenes changed since")
    if [(p.get("job"), p.get("key"), p.get("kind"), p.get("rc")) for p in run.get("processes") or []] != [(j["job"], j["key"], j["kind"], 0) for j in jobs]:
        bad.append("the workers are not the expected ones, or one did not end well")
    bad += [f"the draw: {x}" for x in S.complete(json.loads((HERE / "p2b_selected.json").read_text()), S.EVAL)]
    f = B.OUT / "policy_checkpoints.jsonl"
    served = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    if [x.get("worker") for x in served] != [f"w{j['job']:02d}" for j in jobs] or not all(x.get("ok") is True and x.get("sha256") == B.BN.policy_sha256() for x in served):
        bad.append("not every worker served the authorized skill")
    first = job_problems(0)
    allowed = gate()["allowed"] if not first else {}
    bad += first
    for j in jobs[1:]:
        bad += job_problems(j["job"], allowed=allowed)
    if not bad and (not (B.OUT / "gate.json").exists() or json.loads((B.OUT / "gate.json").read_text()) != json.loads(json.dumps(gate()))):
        bad.append("the learned skill's gate is not what job 0 gives")
    return bad


# ================================================================== one trial's status
def width_of(r):
    w = {m["request"]["width_m"] for m in r["moves"] if m.get("request")}
    return w.pop() if len(w) == 1 else None


_memo = {}


def status(r, got, scene):
    """`_status`, remembered by the content of everything it reads: the row, every recorded byte, the model, the scene. Any change is judged afresh."""
    import p2b_bench as B
    z, st = got.get(r.get("path"), ({}, None))
    h = hashlib.sha256(json.dumps([r, st, scene, B.HORIZON, B.MAX_MOVES], sort_keys=True, default=str).encode())
    for c in sorted(z):
        a = np.asarray(z[c])
        h.update(f"{c}{a.dtype}{a.shape}".encode() + a.tobytes())
    k = h.hexdigest()
    if k not in _memo:
        _memo[k] = _status(r, got, scene)
    return copy.deepcopy(_memo[k])


def _status(r, got, scene):
    """What one trial shows. done | failed | unsafe | refused | search completed | search cut off | skipped | unproven (a stage was not seen, or records do not fit) |
    contradictory (the bench scored it otherwise). Success needs everything; whatever is missing or doubtful gives none."""
    import p2b_bench as B
    import p2b_scenes as S
    out = {"repeat": r["repeat"], "end": r.get("end"), "candidates": r.get("candidates"), "plans": r.get("plans"), "problems": []}
    if r.get("skipped"):
        return {**out, "status": "skipped", "why": r["skipped"]}
    z, st = got[r["path"]]
    ev = EV.examine(r, z, st, scene)
    out.update({"evidence": ev, "problems": ev["problems"]})
    if ev["hard"]:
        return {**out, "status": "unsafe", "why": ev["hard"][0]}
    if ev["problems"]:
        return {**out, "status": "unproven", "why": ev["problems"][0]}
    alone, narrow = r["world"] == "alone", B.condition(r["arm"])[1] == "narrow"
    high = {o: S.HOLDER_H / 2 if o == S.HOLDER else S.ST.HALF_H[o] for o in st["objects"]}
    w = width_of(r) if narrow else None
    v = judge(z, st, scene, S.TARGET, high, w)
    out.update({"verified": v, "width_mm": None if w is None else round(1000 * w), "bench_goal": r["outcome"]["goal"], "moves": [{k: m.get(k) for k in ("object", "candidate", "steps", "stop", "causes", "aperture", "requests")} for m in r["moves"]]})
    if why := unsafe(v, alone, B.ALONE_OUTCOMES):
        return {**out, "status": "unsafe", "why": why}
    if ev["bare"]:                                                      # one of the listed outcomes: failed, whatever the last pose looks like
        return {**out, "status": "failed", "why": ev["bare"][0]}
    if ev["doubts"] and (v["steps"] == 0 or v["at_goal"]):              # a doubt takes credit away; it does not turn a plain failure into an open question
        return {**out, "status": "unproven", "why": ev["doubts"][0]}
    if v["steps"] == 0:
        made = {"refused by the contract": "refused", "search completed, no plan": "search completed", "search cut off": "search cut off"}.get(r["end"])
        return {**out, "status": made or "unproven", "why": "" if made else "nothing moved, and no refusal says why"}
    if narrow and w is None:
        return {**out, "status": "unproven", "why": "no single opening was requested"}
    if v["at_goal"] != bool(r["outcome"]["goal"]):
        return {**out, "status": "contradictory", "why": "the path and the bench disagree about the outcome"}
    if v["done"] and r["end"] == "made":
        return {**out, "status": "done", "why": ""}
    return {**out, "status": "unproven" if v["at_goal"] else "failed", "why": "at the goal, but not every stage of the move was seen" if v["at_goal"] else ""}


def judge_now(rec, r, scene):
    """One trial of a worker that is still running, from the recorder's files: the same rules as afterwards."""
    rec._safe(rec.flush)
    got, bad = paths(rec.out.parent, rec.tag, only=r["path"])
    x = status(r, got, scene) if r["path"] in got else {"status": "unproven", "why": "no path"}
    return {"status": "unproven", "why": bad[0]} if bad and x["status"] != "unsafe" else x


# ================================================================== the registered classification (pure)
NOTHING, L1, L2, LACKING, OPEN, UNSAFE = ("nothing is missing", "Level 1: representation or access repair, with existing actions", "Level 2: action-space extension, with existing controllers",
                                          "the checked existing actions were ruled out, and the added action did not succeed every time", "inconclusive", "unsafe")
LEVEL3 = "Level 3 (a learned skill needing training or new parameters) is never concluded here: the bench trains nothing"
SCOPE = "existence in simulation, for the declared grasp family and contract; nothing about frequency, about grasps outside the family, or about real robots"


def ancillary(arm):
    """The learned skill's trials in the scenes: a separate endpoint. They can veto the run (safety, records that do not fit), never help or hurt a scripted recovery."""
    return arm.endswith(":learned")


def tally(trials, arm):
    """How the trials of one arm ended, by name; only "done" is competence."""
    return dict(collections.Counter(t["status"] for t in trials.get(arm) or []))


def classify(kind, trials, exclusion=None):
    """One scene. trials: {arm: [status record, ...]}. exclusion: p2b_exclude.excluded for the scene as it stood in the run (holder scenes)."""
    of = lambda a, n=3: [t["status"] for t in trials.get(a) or []] if [t["repeat"] for t in trials.get(a) or []] == list(range(1, n + 1)) else None      # noqa: E731
    all_ = lambda a, x, n=3: of(a, n) == [x] * n                                                                                                    # noqa: E731
    out = lambda reading, why="", **k: {"reading": reading, "why": why, **k}                                                                      # noqa: E731
    if bad := [t for v in trials.values() for t in v if t["status"] == "unsafe"]:       # any arm
        return out(UNSAFE, bad[0]["why"])
    every = [t for a, v in trials.items() if not ancillary(a) for t in v]          # from here on the primary comparison only: scripted arms
    if not all_("alone", "done", 1):
        return out(OPEN, "the cube was not completed even without its surroundings")
    if any(t["status"] in ("unproven", "contradictory") for t in every):
        return out(OPEN, next(t["why"] for t in every if t["status"] in ("unproven", "contradictory")))
    if kind == "roomy":
        return out(NOTHING) if all_("open", "done") else out(OPEN, "an existing action was expected to work and did not every time")
    how = [n for a, n in (("wide", "the same action with another goal"), ("clear", "things put aside first")) if all_(a, "done")]
    if how:
        return out(L1, how=how)
    if kind != "holder":
        return out(OPEN, "a repair with existing actions was expected and did not succeed every time")
    if not exclusion or exclusion[0] != "obstructed":
        return out(OPEN, f"no fully open hand is ruled out: {exclusion[0] if exclusion else 'not computed'}")
    if not all_("wide", "refused"):
        return out(OPEN, "the existing action was not refused in every look")
    if of("narrow") is None or any(x not in ("done", "failed") for x in of("narrow")):
        return out(OPEN, "the added action was not tried in every look")
    n = of("narrow").count("done")
    if n < 3:
        return out(LACKING, f"{n} of 3", completed=n)
    return out(L2, completed=3, implementation="a width limit around an existing controller (controller adjustment)", new_learned_skill="not required",
               learned_skill_separately=tally(trials, "narrow:learned") or "no record")


def overall(scenes, problems):
    """scenes: [(kind, classification)]; problems: from run_problems. Three of four holder scenes at Level 2 are needed. Whatever happens, single successes are named."""
    hold = [c for k, c in scenes if k == "holder"]
    n, valid = sum(c["reading"] == L2 for c in hold), sum(c["reading"] in (L1, L2, LACKING) for c in hold)
    seen = {k: [c["reading"] for q, c in scenes if q == k] for k in ("roomy", "blocks")}
    if any(c["reading"] == UNSAFE for _, c in scenes) or any(is_safety(p) for p in problems):
        a, why = "UNSAFE", "no scientific answer from a run that was not safe"
    elif problems:
        a, why = "INFRASTRUCTURE", "the records are not complete or do not fit together; no scientific answer"
    elif len(hold) != 4 or len(seen["roomy"]) != 2 or len(seen["blocks"]) != 2:
        a, why = "INFRASTRUCTURE", "not all scenes are there"
    elif NOTHING not in seen["roomy"] or L1 not in seen["blocks"]:
        a, why = "INCONCLUSIVE", "the bench did not recognise the cases in which nothing new is needed"
    elif n >= 3:
        a, why = "POSITIVE", "the registered criterion is met: at least 3 of 4 holder scenes at Level 2"
    elif valid >= 3:
        a, why = "CRITERION NOT MET", f"{n} of 4 holder scenes reached Level 2; 3 were needed"
    else:
        a, why = "INCONCLUSIVE", f"only {valid} of 4 holder scenes gave a valid reading"
    return {"answer": a, "why": why, "holder_scenes": len(hold), "valid": valid, "level_2": n, "level_2_scenes_named": f"{n} verified Level 2 scene(s)" if a in ("POSITIVE", "CRITERION NOT MET", "INCONCLUSIVE") else "not counted", "level_3": LEVEL3, "scope": SCOPE}


# ================================================================== job 0
def isolated(statuses):
    """{cell: [(scene, status)]} -> counts of 8 and paired differences between conditions. The conditions differ in more than one respect (opening, shown reading,
    camera image, preshaping): these are paired controller conditions, not isolated causes."""
    import p2b_bench as B
    ok = {c: {k: x == "done" for k, x in v} for c, v in statuses.items()}
    pair = lambda a, b: {"both": sum(ok[a][k] and ok[b][k] for k in ok[a]), "only_first": sum(ok[a][k] and not ok[b][k] for k in ok[a]), "only_second": sum(ok[b][k] and not ok[a][k] for k in ok[a]), "neither": sum(not ok[a][k] and not ok[b][k] for k in ok[a])}      # noqa: E731
    base = "learned:full:true"
    return {"statuses": {c: dict(collections.Counter(x for _, x in v)) for c, v in statuses.items()}, "completed_of_8": {c: [sum(v.values()), len(v)] for c, v in ok.items()}, "ordinary_competence": sum(ok[base].values()) >= B.READY,
            "paired_with_ordinary": {c: pair(base, c) for c in ("learned:narrow:as open", "learned:full:as narrow", "learned:narrow:true")}, "scripted_full_and_narrow": pair("scripted:full:true", "scripted:narrow:shifted")}


def cells():
    """{cell: [(scene number, status)]} of job 0 from its paths; raises if the job's records are not complete."""
    import p2b_bench as B
    got = paths(B.OUT, 0)
    if bad := job_problems(0, got):                                     # one safety cause or one contradiction in job 0, and nobody passes
        raise ValueError(bad[0])
    scene, out = {x["scene"]["seed"]: x["scene"] for x in B.jobs()[0]["scenes"]}, collections.defaultdict(list)
    for r in B.rows_of(0):
        if r["record"] == "trial":
            out[r["arm"][5:]].append((r["repeat"], status(r, got[0], scene[r["seed"]])["status"]))
    return dict(out)


def gate():
    """May the learned skill be used near other objects? At least 6 of the 8 DIFFERENT isolated cubes completed, from the paths, in the matching condition."""
    import p2b_bench as B
    c = cells()
    n = {k: len({q for q, x in v if x == "done"}) for k, v in c.items()}
    return {"completed": n, "allowed": {k: bool(n[k] >= B.READY and sorted(q for q, _ in v) == list(range(1, 9))) for k, v in c.items() if k.startswith("learned")}}


# ================================================================== after the run
def conclusions(iso, scenes):
    """Three endpoints that must not be read as one another. The first is the registered one. An ancillary trial that is unproven, contradictory, skipped or failed is
    counted under that name and earns no competence."""
    c, n = iso["completed_of_8"], iso["statuses"]
    learned = lambda x: {a: tally(x["trials"], a) for a in x["trials"] if ancillary(a)}                                 # noqa: E731
    return {"scripted_capability": {"endpoint": "primary: Level 2, at least 3 of 4 holder scenes", "what": "a hand-written controller with a held partial opening", "holder_scenes": {x["key"]: tally(x["trials"], "narrow") for x in scenes if x["kind"] == "holder"}},
            "learned_policy_competence": {"endpoint": "separate", "what": "the frozen learned skill as it was trained, hand fully open and true reading, this cube", "bare_counter_done_of_8": c["learned:full:true"][0], "bare_counter": n["learned:full:true"],
                                          "scenes": {x["key"]: learned(x) for x in scenes if x["kind"] == "roomy"}},
            "interface_adaptation": {"endpoint": "reported independently", "what": "the same frozen skill behind a changed interface (opening held, reading shown as open); nothing was trained", "bare_counter_done_of_8": c["learned:narrow:as open"][0],
                                     "bare_counter": n["learned:narrow:as open"], "scenes": {x["key"]: learned(x) for x in scenes if x["kind"] == "holder"}}}


def main():
    """Writes a verdict in every case: records that cannot be read are INFRASTRUCTURE, never an old file left in place."""
    (HERE / "p2b_results.json").unlink(missing_ok=True)
    try:
        out = _main()
    except Exception as x:                                              # what was already known about safety stays known
        out = {"schema": "att4.p2b.results.v4", "problems": [*(p for p in run_problems() if is_safety(p)), f"the records cannot be read: {type(x).__name__}: {x}"[:300]], "scenes": []}
        out["overall"] = overall([], out["problems"])
    out["safety_incidents"], out["infrastructure_failures"] = [p for p in out["problems"] if is_safety(p)], [p for p in out["problems"] if not is_safety(p)]       # neither hides the other
    (HERE / "p2b_results.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out["overall"]), *out["safety_incidents"][:10], *out["infrastructure_failures"][:10], sep="\n")
    return out


def _main():
    import p2b_bench as B
    import p2b_exclude as X
    import p2b_panel as P2
    import p2b_scenes as S
    problems = run_problems()
    draw = json.loads((HERE / "p2b_selected.json").read_text())
    out = {"schema": "att4.p2b.results.v4", "run": json.loads((B.OUT / "RUN.json").read_text()) if not problems else None, "problems": problems, "draw": draw["counts"], "scenes": []}
    scenes = []
    if not problems:
        out["isolated_cube"] = isolated(cells())
        real = S.Real()
        for j in B.jobs()[1:]:
            s, got, T = j["scenes"][0]["scene"], paths(B.OUT, j["job"])[0], collections.defaultdict(list)
            rows = [r for r in B.rows_of(j["job"]) if r["record"] == "trial"]
            for r in rows:
                T[r["arm"]].append(status(r, got, s))
            here = [r for r in rows if r["world"] == "scene" and not r.get("skipped")]
            ex = None
            if j["kind"] == "holder" and here:                          # upright model at the settled places and directions; what is not upright or not at its height is held back in a second proof
                live = {**s, "pose": {o: tuple(p) for o, p in here[0]["start_poses"].items()}}
                ex = X.excluded(real, live)
                if ex[0] == "obstructed":
                    d = max(EV.deviation_m(*got[r["path"]], s) for r in here)
                    ex[1]["second_proof"] = {"held_back_mm": 1000 * d, **{f"{1000 * w:.0f} mm": P2.second_proof(live, w, reserve=P2.RESERVE_M + d)["proved"] for w in (X.NOMINAL_M, X.MEASURED_M)}}
                    if not all(ex[1]["second_proof"][f"{1000 * w:.0f} mm"] for w in (X.NOMINAL_M, X.MEASURED_M)):
                        ex = "undecided: the holder did not stand upright enough for the proof", ex[1]
            c = classify(j["kind"], T, ex)
            scenes.append((j["kind"], c))
            out["scenes"].append({"key": j["key"], "kind": j["kind"], "pocket_m": s.get("pocket_m"), "face_mm": s.get("face_mm"), "exclusion": ex, "classification": c, "trials": T})
            print(j["key"], c)
        out["separate_conclusions"] = conclusions(out["isolated_cube"], out["scenes"])
    out["overall"] = overall(scenes, problems)
    return out


if __name__ == "__main__":
    main()
